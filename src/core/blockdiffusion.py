"""Block diffusion language model components"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import TransformerEncoder, TransformerEncoderLayer

ClippedScheduleKind = Literal["uniform", "continuous"]


def _validate_clip_bounds(beta: float, omega: float) -> None:
    if not 0.0 <= beta < omega <= 1.0:
        raise ValueError("Require 0 <= beta < omega <= 1")


def clipped_noise_schedule(
    t: float | torch.Tensor,
    beta: float = 0.3,
    omega: float = 0.8,
    *,
    kind: ClippedScheduleKind = "uniform",
) -> float | torch.Tensor:
    """Survival probability alpha under a clipped noise schedule

    Two equivalent views of clipping (same beta, omega):

    - uniform: sample mask rates 1 - alpha ~ U[beta, omega]
      via alpha(t) = 1 - (beta + (omega - beta) * t) for t ~ U[0, 1].
      Does **not** enforce alpha(0) = 1 / alpha(1) = 0; t reparameterizes
      the mask-rate interval (appendix training formula).

    - continuous: a schedule on diffusion time with alpha(0) = 1,
      alpha(1) = 0 — flat outside [beta, omega], linear inside:
      alpha(t) = clamp((omega - t) / (omega - beta), 0, 1), so
      alpha' ≈ 1 / (beta - omega) on the active interval.

    Args:
        t: Timestep in [0, 1] (scalar or tensor).
        beta: Clip lower bound (mask-rate min if uniform; time cut if continuous).
        omega: Clip upper bound (mask-rate max if uniform; time cut if continuous).
        kind: Which clipped parameterization to use.

    Returns:
        Probability of keeping each token unmasked (alpha), same type/shape as t.
    """
    _validate_clip_bounds(beta, omega)

    if kind == "uniform":
        mask_rate = beta + (omega - beta) * t
        return 1.0 - mask_rate

    if kind == "continuous":
        alpha = (omega - t) / (omega - beta)
        if torch.is_tensor(alpha):
            return torch.clamp(alpha, 0.0, 1.0)
        return float(max(0.0, min(1.0, alpha)))

    raise ValueError(f"Unknown clipped schedule kind: {kind!r}")


def clipped_nelbo_weight(
    t: float | torch.Tensor,
    beta: float = 0.3,
    omega: float = 0.8,
    *,
    kind: ClippedScheduleKind = "uniform",
    eps: float = 1e-6,
) -> float | torch.Tensor:
    """Continuous-time NELBO weight alpha' / (1 - alpha) for clipped_noise_schedule.

    Must use the same kind / beta / omega as the schedule that produced
    the noise at time t.

    - uniform: alpha' = beta - omega, weight (beta - omega) / (1 - alpha(t)).
    - continuous: alpha' = 0 outside (beta, omega); inside,
      weight -1 / (t - beta).
    """
    _validate_clip_bounds(beta, omega)

    if kind == "uniform":
        mask_rate = beta + (omega - beta) * t
        if torch.is_tensor(mask_rate):
            return (beta - omega) / mask_rate.clamp_min(eps)
        return (beta - omega) / max(float(mask_rate), eps)

    if kind == "continuous":
        if torch.is_tensor(t):
            in_range = (t > beta) & (t < omega)
            weight = -1.0 / (t - beta).clamp_min(eps)
            return torch.where(in_range, weight, torch.zeros_like(weight))
        if beta < float(t) < omega:
            return -1.0 / max(float(t) - beta, eps)
        return 0.0

    raise ValueError(f"Unknown clipped schedule kind: {kind!r}")


def absorbing_diffusion_matrix(
    alpha: float,
    vocab_size: int,
    mask_token_id: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Absorbing-mask diffusion matrix Q_t.

    Columns are categorical parameters for
    q(x_t | x_s) = Cat(x_t; Q_t @ one_hot(x_s)):

    - non-mask j: stay at j with probability alpha, move to mask with 1 - alpha;
    - mask state is absorbing (Q[m, m] = 1).
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if not 0 <= mask_token_id < vocab_size:
        raise ValueError("mask_token_id must be in [0, vocab_size)")

    q = torch.zeros(vocab_size, vocab_size, device=device, dtype=dtype)
    q.fill_diagonal_(alpha)
    q[mask_token_id, :] = 1.0 - alpha
    q[:, mask_token_id] = 0.0
    q[mask_token_id, mask_token_id] = 1.0
    return q


def forward_process(
    input_ids: torch.Tensor,
    mask_token_id: int,
    alpha: float,
    vocab_size: int,
) -> torch.Tensor:
    """Forward process q(x_t | x) = Cat(x_t; Q_bar_t x).

    For the absorbing-mask process, the marginal Q_bar_t has the same form as
    Q_t with survival probability alpha.

    Args:
        input_ids: (batch, seq) clean token ids.
        mask_token_id: absorbing mask index m.
        alpha: survival probability (probability of remaining unmasked).
        vocab_size: vocabulary size V.

    Returns:
        (batch, seq) noisy token ids x_t.
    """
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    q_bar = absorbing_diffusion_matrix(
        alpha,
        vocab_size,
        mask_token_id,
        device=input_ids.device,
        dtype=torch.float32,
    )
    # Column x of Q_bar_t is the categorical over x_t | x
    probs = q_bar[:, input_ids].permute(1, 2, 0).contiguous()
    flat = probs.view(-1, vocab_size)
    return torch.multinomial(flat, num_samples=1).view_as(input_ids)


def mask_noise(
    input_ids: torch.Tensor,
    mask_token_id: int,
    t: float,
    schedule: Callable[..., float | torch.Tensor] = clipped_noise_schedule,
    vocab_size: int | None = None,
    **schedule_kwargs: Any,
) -> tuple[torch.Tensor, float]:
    """Apply the absorbing forward process at time t via Q_bar_t.

    Args:
        input_ids: (batch_size, seq_len) clean token IDs.
        mask_token_id: ID of the [MASK] token.
        t: Diffusion timestep in [0, 1].
        schedule: Maps t to survival probability alpha.
        vocab_size: Vocabulary size for Q_bar_t. Defaults to
            max(input_ids.max(), mask_token_id) + 1.
        **schedule_kwargs: Arguments forwarded to schedule.

    Returns:
        noisy_ids: Corrupted token IDs, same shape as input_ids.
        alpha: Survival probability used in Q_bar_t.
    """
    alpha = schedule(t, **schedule_kwargs)
    alpha = float(alpha.item() if torch.is_tensor(alpha) else alpha)

    if vocab_size is None:
        vocab_size = int(max(int(input_ids.max().item()), mask_token_id) + 1)

    noisy_ids = forward_process(input_ids, mask_token_id, alpha, vocab_size)
    return noisy_ids, alpha


def block_causal_mask(
    seq_len: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Build a block-causal attention mask M_BC (True = attend).

    Tokens may attend within their block and to all earlier blocks,
    but not to later blocks.

    Args:
        seq_len: Sequence length.
        block_size: Number of tokens per block.
        device: Device for the returned mask.

    Returns:
        (seq_len, seq_len) bool mask where True means the key may be attended to
        (SDPA convention).
    """
    positions = torch.arange(seq_len, device=device)
    block_ids = positions // block_size

    return block_ids[None, :] <= block_ids[:, None]

class BlockDiffusionTransformer(nn.Module):
    """Block Diffusion Transformer."""

    def __init__(
        self,
        block_size: int,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        activation: str | Callable[[torch.Tensor], torch.Tensor] = "gelu",
        norm_first: bool = True,
        pad_token_id: int = 0,
        mask_token_id: int | None = None,
        noise_beta: float = 0.3,
        noise_omega: float = 0.8,
        noise_schedule_kind: ClippedScheduleKind = "uniform",
    ):
        super().__init__()

        assert max_seq_len % block_size == 0, "max_seq_len must be divisible by block_size"
        if noise_schedule_kind not in ("uniform", "continuous"):
            raise ValueError(
                f"noise_schedule_kind must be 'uniform' or 'continuous', got {noise_schedule_kind!r}"
            )

        self.block_size = block_size
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.mask_token_id = vocab_size - 1 if mask_token_id is None else mask_token_id
        self.noise_beta = noise_beta
        self.noise_omega = noise_omega
        self.noise_schedule_kind = noise_schedule_kind

        if not 0 <= self.mask_token_id < vocab_size:
            raise ValueError("mask_token_id must be in [0, vocab_size)")

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        encoder_layer = TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
        )
        self.encoder = TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
