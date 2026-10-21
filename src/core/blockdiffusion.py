"""Block diffusion language model components."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
import torch

def clipped_noise_schedule(
    t: float | torch.Tensor,
    beta: float=0.3,
    omega: float=0.8,
) -> float | torch.Tensor:
    """Sample a keep probability using clipped mask-rate schedule.

    Args:
        t: Diffusion timestep in [0, 1].
        beta: Minimum mask rate.
        omega: Maximum mask rate.

    Returns:
    """
    if not 0.0 <= beta < omega <= 1.0:
        raise ValueError("Require 0 <= beta < omega <= 1")

    return torch.clamp(torch.tensor((omega - t) / (omega - beta)), 0.0, 1.0)

def mask_noise(
    input_ids: torch.Tensor,
    mask_token_id: int,
    t: float,
    schedule: Callable[..., float | torch.Tensor] = clipped_noise_schedule,
    **schedule_kwargs: Any,
) -> tuple[torch.Tensor, float]:
    """
    Independently mask tokens with probability 1 - schedule(t)

    Args:
        input_ids: (batch_size, seq_len) clean token IDs.
        mask_token_id: ID of the [MASK] token.
        t: Diffusion timestep in [0, 1].
        schedule: Maps t to the probability of keeping a token.
        **schedule_kwargs: Arguments forwarded to schedule.

    Returns:
        noisy_ids: Corrupted token IDs, same shape as input_ids.
        keep_prob: Probability of keeping each token unmasked.
    """
    keep_prob = schedule(t, **schedule_kwargs)
    keep_prob = float(keep_prob.item() if torch.is_tensor(keep_prob) else keep_prob)

    if not 0.0 <= keep_prob <= 1.0:
        raise ValueError("keep_prob must be in [0, 1]")

    mask = torch.rand(input_ids.shape, device=input_ids.device) >= keep_prob

    noisy_ids = input_ids.clone()
    noisy_ids[mask] = mask_token_id

    return noisy_ids, keep_prob
