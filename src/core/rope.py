"""Rotary position embeddings."""

from __future__ import annotations

import torch


def rope_cache(head_dim: int, max_pos: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables of shape (max_pos, head_dim/2)."""
    # 0, 2, 4, ... (hd/2 values)
    i = torch.arange(0, head_dim, 2).float()
    # (hd/2,)
    inv_freq = 1.0 / (base ** (i / head_dim))
    # (max_pos,)
    pos = torch.arange(max_pos).float()
    # (max_pos, hd/2)
    angles = torch.outer(pos, inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Rotate x (B, h, T, hd) by the angles of pos (B, T); positions may be arbitrary."""
    # (B, 1, T, hd/2)
    c = cos[pos][:, None]
    s = sin[pos][:, None]
    # each (B, h, T, hd/2)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
