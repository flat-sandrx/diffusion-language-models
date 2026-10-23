"""Transformer encoder components with optional KV caching."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

# Per-layer cache: (key, value) with shape (batch, nhead, seq_len, head_dim)
PastKeyValues = list[tuple[torch.Tensor, torch.Tensor]]


class TransformerAttention(nn.Module):
    """Multi-head attention with optional per-layer KV cache."""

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

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            q: (batch_size, q_len, d_model) query embeddings
            k: (batch_size, kv_len, d_model) key embeddings
            v: (batch_size, kv_len, d_model) value embeddings
            attn_mask: optional attention mask for scaled_dot_product_attention
                        (True indicates values to participate in attention)
            past_kv: optional (past_k, past_v) cached from earlier steps
            use_cache: if True (default), also return full (k, v) including past_kv
        Returns:
            (batch_size, q_len, d_model) attended embeddings, or
            (output, (k, v)) when use_cache is True
        """
        batch_size, q_len, d_model = q.shape
        kv_len = k.shape[1]

        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)

        # (batch_size, seq_len, d_model) -> (batch_size, nhead, seq_len, head_dim)
        q = q.view(batch_size, q_len, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, kv_len, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, kv_len, self.nhead, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )

        # (batch_size, nhead, q_len, head_dim) -> (batch_size, q_len, d_model)
        y = y.transpose(1, 2).contiguous().view(batch_size, q_len, d_model)
        y = self.out_proj(y)

        if use_cache:
            return y, (k, v)
        return y


class TransformerEncoderLayer(nn.Module):
    """Encoder layer with self-attention and FFN, matching TransformerEncoderLayer layout."""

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
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            src: (batch_size, seq_len, d_model) layer input.
            attn_mask: optional mask for self-attention (True = attend).
            past_kv: optional cached (k, v) for this layer from earlier steps.
            use_cache: if True (default), also return this layer's present (k, v).

        Returns:
            (batch_size, seq_len, d_model) layer output, or
            (output, present_kv) when use_cache is True.
        """
        x = src
        present_kv = None
        if self.norm_first:
            sa_out = self._sa_block(
                self.norm1(x), attn_mask, past_kv=past_kv, use_cache=use_cache
            )
            if use_cache:
                sa_out, present_kv = sa_out
            x = x + sa_out
            x = x + self._ff_block(self.norm2(x))
        else:
            sa_out = self._sa_block(x, attn_mask, past_kv=past_kv, use_cache=use_cache)
            if use_cache:
                sa_out, present_kv = sa_out
            x = self.norm1(x + sa_out)
            x = self.norm2(x + self._ff_block(x))
        if use_cache:
            return x, present_kv
        return x

    def _sa_block(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Self-attention sublayer with residual dropout; optionally returns KV."""
        out = self.self_attn(
            x, x, x, attn_mask=attn_mask, past_kv=past_kv, use_cache=use_cache
        )
        if use_cache:
            out, present_kv = out
            return self.dropout1(out), present_kv
        return self.dropout1(out)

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

    def forward(
        self,
        src: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        past_key_values: PastKeyValues | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, PastKeyValues]:
        """
        Args:
            src: (batch_size, seq_len, d_model) encoder input.
            attn_mask: optional attention mask shared across layers (True = attend).
            past_key_values: optional list of per-layer (k, v) caches from
                earlier steps (same length as self.layers).
            use_cache: if True (default), also return updated per-layer caches.

        Returns:
            (batch_size, seq_len, d_model) encoder output, or
            (output, presents) when use_cache is True, where presents
            is a list of (k, v) with one entry per layer.
        """
        output = src
        presents: PastKeyValues = []
        for i, layer in enumerate(self.layers):
            past_kv = None if past_key_values is None else past_key_values[i]
            output = layer(
                output, attn_mask=attn_mask, past_kv=past_kv, use_cache=use_cache
            )
            if use_cache:
                output, present_kv = output
                presents.append(present_kv)
        if use_cache:
            return output, presents
        return output
