"""Transformer encoder components with optional KV caching."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import apply_rope


def attention_mask_key_padding(
    attn_mask: torch.Tensor,
    padding_mask: torch.Tensor,
) -> torch.Tensor:
    """AND a structural attn_mask with a (batch, key_len) padding mask.

    Args:
        attn_mask: structural attention pattern (True = attend), e.g. (L, S).
        padding_mask: (batch, key_len) mask (1/True = valid key).

    Returns:
        attn_mask & padding_mask[:, None, None, :], typically (B, 1, L, S).
    """
    return attn_mask & padding_mask.bool()[:, None, None, :]


class SinusoidalPositionEncoding(nn.Module):
    """Absolute sinusoidal position encodings

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    The table is a non-persistent buffer.
    """

    def __init__(
        self,
        d_model: int,
        max_len: int = 512,
        *,
        device=None,
        dtype=None,
    ):
        """
        Args:
            d_model: embedding dimension (must be even so sin/cos pair evenly).
            max_len: number of positions to precompute.
            device: optional device for the PE buffer.
            dtype: optional dtype for the PE buffer.
        """
        super().__init__()
        assert d_model % 2 == 0, f"d_model must be even, got {d_model}"
        if dtype is None:
            dtype = torch.float32
        pe = torch.zeros(max_len, d_model, device=device, dtype=dtype)
        pos = torch.arange(max_len, device=device, dtype=dtype).unsqueeze(1)
        embedding_index = torch.arange(0, d_model, 2, device=device, dtype=dtype)
        denom = 10000.0 ** (embedding_index / d_model)
        pe[:, 0::2] = torch.sin(pos / denom)
        pe[:, 1::2] = torch.cos(pos / denom)
        self.register_buffer("pe", pe, persistent=False)
        self.max_len = max_len
        self.d_model = d_model

    def forward(self, x: torch.Tensor, start: int = 0) -> torch.Tensor:
        """Add position encodings to token embeddings.

        Args:
            x: (batch, seq_len, d_model) token embeddings.
            start: absolute position of the first token (for cached decode).

        Returns:
            (batch, seq_len, d_model) embeddings + PE.
        """
        seq_len = x.shape[1]
        end = start + seq_len
        if end > self.max_len:
            raise ValueError(
                f"position end {end} exceeds max_len {self.max_len}"
            )
        return x + self.pe[start:end]


class KVCache:
    """Preallocated per-layer K/V store with a write length cursor."""

    def __init__(
        self,
        batch_size: int,
        nhead: int,
        max_len: int,
        head_dim: int,
        *,
        device=None,
        dtype=None,
    ):
        self.max_len = max_len
        self.k = torch.zeros(
            batch_size, nhead, max_len, head_dim, device=device, dtype=dtype
        )
        self.v = torch.zeros_like(self.k)
        self.length = 0

    def view(self, end: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return K/V prefixes along the sequence axis: [:, :, :end].

        If end is None, uses the current write cursor (self.length).
        """
        end = self.length if end is None else end
        return self.k[:, :, :end], self.v[:, :, :end]

    def write(self, start: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Overwrite K/V at [start:start+seq_len] and bump length to at least that end.

        k/v are (batch, nhead, seq_len, head_dim); seq_len is the write width.
        """
        end = start + k.shape[2]
        if end > self.max_len:
            raise ValueError(
                f"cache write end {end} exceeds max_len {self.max_len}"
            )
        self.k[:, :, start:end] = k
        self.v[:, :, start:end] = v
        self.length = max(self.length, end)

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """Write newly projected K/V at the current length cursor."""
        self.write(self.length, k, v)

    def reset(self) -> None:
        """Zero K/V and reset the write cursor; keep storage."""
        if self.k is not None:
            self.k.zero_()
            self.v.zero_()
        self.length = 0

    def release(self) -> None:
        """Free K/V buffers."""
        self.k = None
        self.v = None
        self.length = 0


class TransformerAttention(nn.Module):
    """Multi-head attention with an optional per-layer :class:`KVCache`."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.0,
        bias: bool = True,
        device=None,
        dtype=None,
    ):
        """
        Args:
            d_model: embedding dimension (must be divisible by nhead).
            nhead: number of attention heads.
            dropout: dropout probability applied inside SDPA during training.
            bias: whether Q/K/V/out projections use bias.
            device: optional device for parameters.
            dtype: optional dtype for parameters.
        """
        super().__init__()

        assert d_model % nhead == 0

        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, d_model, bias=bias, device=device, dtype=dtype)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias, device=device, dtype=dtype)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias, device=device, dtype=dtype)

        self.out_proj = nn.Linear(d_model, d_model, bias=bias, device=device, dtype=dtype)

        self.cache: KVCache | None = None

    def init_cache(
        self,
        batch_size: int,
        max_len: int,
        *,
        device=None,
        dtype=None,
    ) -> KVCache:
        """Allocate (or replace) the preallocated KV cache."""
        self.cache = KVCache(
            batch_size,
            self.nhead,
            max_len,
            self.head_dim,
            device=device,
            dtype=dtype,
        )
        return self.cache

    def reset_cache(self) -> None:
        """Zero the KV cache and reset the write cursor; keep storage."""
        if self.cache is not None:
            self.cache.reset()

    def release_cache(self) -> None:
        """Drop the KV cache and free its storage."""
        if self.cache is not None:
            self.cache.release()
            self.cache = None

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        rope: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Args:
            q: (batch_size, q_len, d_model) query embeddings
            k: (batch_size, kv_len, d_model) key embeddings
            v: (batch_size, kv_len, d_model) value embeddings
            attn_mask: optional attention mask for scaled_dot_product_attention
                        (True indicates values to participate in attention)
            use_cache: if True, attend to self.cache and append newly
                projected K/V (requires init_cache). If False, ignore
                self.cache entirely.
            past_kv: optional explicit (k, v) prefix to prepend (e.g.
                cache.k[:, :, :start]). Mutually exclusive with use_cache;
                does not write.
            rope: optional (cos, sin, pos) rotary embedding applied to q and k_new,
                with pos of shape (batch_size, seq_len) (q_len == kv_len)
        Returns:
            (batch_size, q_len, d_model) attended embeddings
        """
        batch_size, q_len, d_model = q.shape
        kv_len = k.shape[1]

        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)

        # (batch_size, seq_len, d_model) -> (batch_size, nhead, seq_len, head_dim)
        q = q.view(batch_size, q_len, self.nhead, self.head_dim).transpose(1, 2)
        k_new = k.view(batch_size, kv_len, self.nhead, self.head_dim).transpose(1, 2)
        v_new = v.view(batch_size, kv_len, self.nhead, self.head_dim).transpose(1, 2)

        if use_cache and past_kv is not None:
            raise ValueError("use_cache and past_kv are mutually exclusive")

        if rope is not None:
            q = apply_rope(q, *rope)
            k_new = apply_rope(k_new, *rope)

        if use_cache:
            if self.cache is None:
                raise RuntimeError(
                    "KV cache not initialized; call init_cache(batch_size, max_len) first"
                )
            if self.cache.k.shape[0] != batch_size:
                raise ValueError(
                    f"cache batch size {self.cache.k.shape[0]} != input batch {batch_size}; "
                    "call init_cache(...) again"
                )
            if self.cache.length > 0:
                past_k, past_v = self.cache.view()
                k = torch.cat([past_k, k_new], dim=2)
                v = torch.cat([past_v, v_new], dim=2)
            else:
                k, v = k_new, v_new
            self.cache.append(k_new, v_new)
        elif past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k_new], dim=2)
            v = torch.cat([past_v, v_new], dim=2)
        else:
            k, v = k_new, v_new

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )

        # (batch_size, nhead, q_len, head_dim) -> (batch_size, q_len, d_model)
        y = y.transpose(1, 2).contiguous().view(batch_size, q_len, d_model)
        return self.out_proj(y)


class TransformerEncoderLayer(nn.Module):
    """Encoder layer with self-attention and FFN"""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str | nn.Module = "relu",
        layer_norm_eps: float = 1e-5,
        norm_first: bool = False,
        bias: bool = True,
        device=None,
        dtype=None,
    ):
        """
        Args:
            d_model: embedding dimension.
            nhead: number of attention heads.
            dim_feedforward: hidden size of the position-wise FFN.
            dropout: dropout on attention output and FFN.
            activation: "relu", "gelu", or an nn.Module.
            layer_norm_eps: epsilon for LayerNorm.
            norm_first: if True, pre-norm (norm before attn/FFN); else post-norm.
            bias: whether linear layers and LayerNorm use bias.
            device: optional device for parameters.
            dtype: optional dtype for parameters.
        """
        super().__init__()
        if isinstance(activation, str):
            activation = {"gelu": nn.GELU, "relu": nn.ReLU}[activation]()

        self.self_attn = TransformerAttention(
            d_model, nhead, dropout, bias=bias, device=device, dtype=dtype
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward, bias=bias, device=device, dtype=dtype),
            activation,
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model, bias=bias, device=device, dtype=dtype),
        )
        self.norm1 = nn.LayerNorm(
            d_model, eps=layer_norm_eps, bias=bias, device=device, dtype=dtype
        )
        self.norm2 = nn.LayerNorm(
            d_model, eps=layer_norm_eps, bias=bias, device=device, dtype=dtype
        )
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm_first = norm_first

    def forward(
        self,
        src: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        rope: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Args:
            src: (batch_size, seq_len, d_model) layer input.
            attn_mask: optional mask for self-attention (True = attend).
            use_cache: forwarded to self-attention KV cache.
            past_kv: optional explicit K/V prefix (see TransformerAttention).
            rope: optional (cos, sin, pos) forwarded to self-attention.

        Returns:
            (batch_size, seq_len, d_model) layer output.
        """
        x = src
        if self.norm_first:
            x = x + self._sa_block(
                self.norm1(x),
                attn_mask,
                use_cache=use_cache,
                past_kv=past_kv,
                rope=rope,
            )
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(
                x
                + self._sa_block(
                    x,
                    attn_mask,
                    use_cache=use_cache,
                    past_kv=past_kv,
                    rope=rope,
                )
            )
            x = self.norm2(x + self._ff_block(x))
        return x

    def _sa_block(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None,
        use_cache: bool = False,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        rope: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Self-attention sublayer with residual dropout."""
        return self.dropout1(
            self.self_attn(
                x,
                x,
                x,
                attn_mask=attn_mask,
                use_cache=use_cache,
                past_kv=past_kv,
                rope=rope,
            )
        )

    def _ff_block(self, x: torch.Tensor) -> torch.Tensor:
        """Position-wise feed-forward sublayer with residual dropout."""
        return self.dropout2(self.ffn(x))


class TransformerEncoder(nn.Module):
    """Stack of TransformerEncoderLayer modules with per-layer KV caching."""

    def __init__(self, encoder_layer: TransformerEncoderLayer, num_layers: int):
        """
        Args:
            encoder_layer: prototype layer; deep-copied num_layers times.
            num_layers: depth of the encoder stack.
        """
        super().__init__()
        self.layers = nn.ModuleList(
            [copy.deepcopy(encoder_layer) for _ in range(num_layers)]
        )

    @property
    def cache_len(self) -> int:
        """Number of positions currently stored in the KV cache."""
        if not self.layers:
            return 0
        cache = self.layers[0].self_attn.cache
        return 0 if cache is None else cache.length

    def init_cache(
        self,
        batch_size: int,
        max_len: int,
        *,
        device=None,
        dtype=None,
    ) -> None:
        """Preallocate the KV cache on every layer."""
        for layer in self.layers:
            layer.self_attn.init_cache(
                batch_size, max_len, device=device, dtype=dtype
            )

    def reset_cache(self) -> None:
        """Zero each layer's KV cache; keep storage."""
        for layer in self.layers:
            layer.self_attn.reset_cache()

    def release_cache(self) -> None:
        """Drop each layer's KV cache and free storage."""
        for layer in self.layers:
            layer.self_attn.release_cache()

    def forward(
        self,
        src: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        rope: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Args:
            src: (batch_size, seq_len, d_model) encoder input.
            attn_mask: optional attention mask shared across layers (True = attend).
            use_cache: if True, attend to each layer's cache and append new K/V.
                If False, ignore module caches (plain attention unless past_kv).
            past_kv: optional per-layer (k, v) prefixes to prepend without
                writing (e.g. cache.k[:, :, :start] views).
            rope: optional (cos, sin, pos) rotary embedding shared across layers.
            rope: optional (cos, sin, pos) rotary embedding shared across layers.

        Returns:
            (batch_size, seq_len, d_model) encoder output.
        """
        output = src
        for i, layer in enumerate(self.layers):
            layer_past = None if past_kv is None else past_kv[i]
            output = layer(
                output,
                attn_mask=attn_mask,
                use_cache=use_cache,
                past_kv=layer_past,
                rope=rope,
            )
        return output
