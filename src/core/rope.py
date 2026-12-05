"""Rotary position embeddings."""

from __future__ import annotations

import torch


def rope_cache(
    head_dim: int,
    max_pos: int,
    base: float = 10000.0,
    *,
    device=None,
    dtype=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables of shape (max_pos, head_dim/2)."""
    if dtype is None:
        dtype = torch.float32
    # 0, 2, 4, ... (hd/2 values)
    i = torch.arange(0, head_dim, 2, device=device, dtype=dtype)
    # (hd/2,)
    inv_freq = 1.0 / (base ** (i / head_dim))
    # (max_pos,)
    pos = torch.arange(max_pos, device=device, dtype=dtype)
    # (max_pos, hd/2)
    angles = torch.outer(pos, inv_freq)
    return angles.cos(), angles.sin()


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x (B, h, T, hd) by angles whose last dim is hd/2.

    cos/sin are cast to x.dtype so the product stays in the activation dtype.
    (T, hd/2) and (B, T, hd/2) broadcast over heads.
    """
    if cos.dtype != x.dtype:
        cos = cos.to(dtype=x.dtype)
        sin = sin.to(dtype=x.dtype)
    if cos.dim() == 2:
        cos = cos[None, None]
        sin = sin[None, None]
    elif cos.dim() == 3:
        cos = cos[:, None]
        sin = sin[:, None]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos: torch.Tensor
) -> torch.Tensor:
    """Rotate x (B, h, T, hd) by the angles of pos (B, T) or (T,)."""
    if pos.dim() == 1:
        pos = pos.unsqueeze(0)
    return apply_rotary(x, cos[pos], sin[pos])
