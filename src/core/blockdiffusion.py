"""Block diffusion language model components"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
import torch
import torch.nn as nn

from core.transformer import TransformerEncoder, TransformerEncoderLayer


def clipped_noise_schedule(
    t: float | torch.Tensor,
    beta: float = 0.3,
    omega: float = 0.8,
) -> float | torch.Tensor:
    """Keep probability under a clipped mask-rate schedule.

    Args:
        t: Diffusion timestep in [0, 1] (scalar or tensor).
        beta: Minimum mask rate.
        omega: Maximum mask rate.

    Returns:
        Probability of keeping each token unmasked, same type/shape as t.
    """
    if not 0.0 <= beta < omega <= 1.0:
        raise ValueError("Require 0 <= beta < omega <= 1")

    keep = (omega - t) / (omega - beta)
    if torch.is_tensor(t):
        return torch.clamp(keep, 0.0, 1.0)
    return float(max(0.0, min(1.0, keep)))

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


def block_causal_mask(
    seq_len: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Build a block-causal attention mask

    Tokens may attend within their block and to all earlier blocks,
    but not to later blocks.

    Args:
        seq_len: Sequence length.
        block_size: Number of tokens per block.
        device: Device for the returned mask.

    Returns:
        (seq_len, seq_len) bool mask where True means attention is forbidden.
    """
    positions = torch.arange(seq_len, device=device)
    block_ids = positions // block_size

    return block_ids[None, :] > block_ids[:, None]


class BlockDiffusionTransformer(nn.Module):
    """Block Diffusion Transformer"""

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
        activation: str | nn.Module = "gelu",
        layer_norm_eps: float = 1e-5,
        batch_first: bool = True,
        norm_first: bool = True,
        bias: bool = True,
        device=None,
        dtype=None,
        pad_token_id: int = 0,
        loss_fn: nn.Module | None = None,
    ):
        super().__init__()

        assert max_seq_len % block_size == 0, "max_seq_len must be divisible by block_size"
        if not batch_first:
            raise ValueError("BlockDiffusionTransformer requires batch_first=True")

        self.block_size = block_size
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.norm_first = norm_first
        self.pad_token_id = pad_token_id
        self.loss_fn = loss_fn or nn.CrossEntropyLoss(ignore_index=pad_token_id)

        self.tok_emb = nn.Embedding(
            vocab_size, d_model, padding_idx=pad_token_id, device=device, dtype=dtype
        )
        self.pos_emb = nn.Embedding(max_seq_len, d_model, device=device, dtype=dtype)
        self.drop = nn.Dropout(dropout)

        encoder_layer = TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            layer_norm_eps=layer_norm_eps,
            norm_first=norm_first,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.encoder = TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.ln_f = nn.LayerNorm(
            d_model, eps=layer_norm_eps, bias=bias, device=device, dtype=dtype
        )
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False, device=device, dtype=dtype)
        self.lm_head.weight = self.tok_emb.weight
