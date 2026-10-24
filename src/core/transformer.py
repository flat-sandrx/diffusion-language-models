"""Transformer encoder components with optional KV caching."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerAttention(nn.Module):
    """Multi-head attention with optional per-layer KV cache buffers."""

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

        self.register_buffer("cache_k", None, persistent=False)
        self.register_buffer("cache_v", None, persistent=False)

    def reset_cache(self) -> None:
        """Clear the KV cache."""
        self.cache_k = None
        self.cache_v = None

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            q: (batch_size, q_len, d_model) query embeddings
            k: (batch_size, kv_len, d_model) key embeddings
            v: (batch_size, kv_len, d_model) value embeddings
            attn_mask: optional attention mask for scaled_dot_product_attention
                        (True indicates values to participate in attention)
            use_cache: if True, write new K/V into the module cache and attend
                over the full cache; if False and the cache is non-empty, attend
                to cache + current K/V without writing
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
        k = k.view(batch_size, kv_len, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, kv_len, self.nhead, self.head_dim).transpose(1, 2)

        if self.cache_k is not None and self.cache_k.shape[0] == batch_size:
            k = torch.cat([self.cache_k, k], dim=2)
            v = torch.cat([self.cache_v, v], dim=2)
            
        if use_cache:
            self.cache_k, self.cache_v = k, v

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
    ) -> torch.Tensor:
        """
        Args:
            src: (batch_size, seq_len, d_model) layer input.
            attn_mask: optional mask for self-attention (True = attend).
            use_cache: forwarded to self-attention KV cache.

        Returns:
            (batch_size, seq_len, d_model) layer output.
        """
        x = src
        if self.norm_first:
            x = x + self._sa_block(self.norm1(x), attn_mask, use_cache=use_cache)
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(x + self._sa_block(x, attn_mask, use_cache=use_cache))
            x = self.norm2(x + self._ff_block(x))
        return x

    def _sa_block(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        """Self-attention sublayer with residual dropout."""
        return self.dropout1(
            self.self_attn(x, x, x, attn_mask=attn_mask, use_cache=use_cache)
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
        cache_k = self.layers[0].self_attn.cache_k
        return 0 if cache_k is None else cache_k.shape[2]

    def reset_cache(self) -> None:
        """Reset the KV cache write pointer on every layer."""
        for layer in self.layers:
            layer.self_attn.reset_cache()

    def forward(
        self,
        src: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            src: (batch_size, seq_len, d_model) encoder input.
            attn_mask: optional attention mask shared across layers (True = attend).
            use_cache: if True, write K/V into each layer's cache; if False and a
                cache is present, attend to it without writing.

        Returns:
            (batch_size, seq_len, d_model) encoder output.
        """
        output = src
        for layer in self.layers:
            output = layer(output, attn_mask=attn_mask, use_cache=use_cache)
        return output
