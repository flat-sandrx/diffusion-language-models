"""Position encoding modules."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from .rope import apply_rotary, rope_cache


class PositionEncoding(nn.Module, ABC):
    """Token position encoding.

    Call the module to embed tokens. Override :meth:`encode_qk` for a Q/K
    transform in attention (e.g. RoPE); the default returns None.
    """

    @abstractmethod
    def forward(
        self, x: torch.Tensor, start: int = 0, pos: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Embed tokens with positions; x is (batch, seq, d_model)."""

    def encode_qk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        start: int = 0,
        pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Optional Q/K transform; default returns None (no change)."""
        return None


class SinusoidalPositionEncoding(PositionEncoding):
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

    def forward(
        self, x: torch.Tensor, start: int = 0, pos: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Add position encodings to token embeddings.

        Args:
            x: (batch, seq_len, d_model) token embeddings.
            start: absolute position of the first token (for cached decode).
            pos: optional index tensor (seq,) or (batch, seq); when set,
                replaces the contiguous start range.

        Returns:
            (batch, seq_len, d_model) embeddings + PE.
        """
        if pos is None:
            seq_len = x.shape[1]
            end = start + seq_len
            if end > self.max_len:
                raise ValueError(
                    f"position end {end} exceeds max_len {self.max_len}"
                )
            return x + self.pe[start:end]
        if pos.dim() == 1:
            return x + self.pe[pos]
        return x + self.pe[pos]


class RotaryPositionEncoding(PositionEncoding):
    """Rotary position encodings applied to Q/K after projection.

    Calling the module embeds tokens (identity: RoPE is not an embedding add).
    Use :meth:`encode_qk` as qk_encoder on the transformer forward.
    """

    def __init__(
        self,
        head_dim: int,
        max_len: int = 512,
        base: float = 10000.0,
        *,
        device=None,
        dtype=None,
    ):
        super().__init__()
        assert head_dim % 2 == 0, f"head_dim must be even, got {head_dim}"
        cos, sin = rope_cache(
            head_dim, max_len, base, device=device, dtype=dtype
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.head_dim = head_dim
        self.max_len = max_len
        self.base = base

    def forward(
        self, x: torch.Tensor, start: int = 0, pos: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Token embedding path: return x unchanged."""
        return x

    def encode_qk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        start: int = 0,
        pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Rotate Q and K of shape (batch, heads, seq, head_dim)."""
        cos, sin = self._angles(q.shape[-2], start, pos)
        if cos.dtype != q.dtype:
            cos = cos.to(dtype=q.dtype)
            sin = sin.to(dtype=q.dtype)
        return apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)

    def _angles(
        self,
        seq_len: int,
        start: int,
        pos: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cos/sin for this sequence, shaped (T, hd/2) or (B, T, hd/2).

        Contiguous positions slice the cached table. Explicit ids are gathered
        once and shared by Q and K.
        """
        if pos is None:
            if start < 0:
                raise ValueError(f"start must be >= 0, got {start}")
            end = start + seq_len
            if end > self.max_len:
                raise ValueError(
                    f"position end {end} exceeds max_len {self.max_len}"
                )
            return self.cos[start:end], self.sin[start:end]
        if pos.dim() == 1:
            pos = pos.unsqueeze(0)
        elif pos.dim() != 2:
            raise ValueError(
                f"pos must be (seq,) or (batch, seq), got shape {tuple(pos.shape)}"
            )
        if pos.shape[-1] != seq_len:
            raise ValueError(
                f"pos length {pos.shape[-1]} != sequence length {seq_len}"
            )
        if pos.device != self.cos.device:
            pos = pos.to(self.cos.device)
        return self.cos[pos], self.sin[pos]
