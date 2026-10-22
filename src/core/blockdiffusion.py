"""Block diffusion language model components"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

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


class BlockAttention(nn.Module):
    """Multi-head attention for block diffusion"""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.0,
    ):
        super().__init__()

        assert d_model % nhead == 0

        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            q: (batch_size, q_len, d_model) query embeddings
            k: (batch_size, kv_len, d_model) key embeddings
            v: (batch_size, kv_len, d_model) value embeddings
            attn_mask: optional attention mask for scaled_dot_product_attention
                        (True indicates values to participate in attention)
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

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )

        # (batch_size, nhead, q_len, head_dim) -> (batch_size, q_len, d_model)
        y = y.transpose(1, 2).contiguous().view(batch_size, q_len, d_model)

        return self.out_proj(y)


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
        pad_token_id: int = 0,
        loss_fn: nn.Module | None = None,
    ):
        super().__init__()

        assert max_seq_len % block_size == 0, "max_seq_len must be divisible by block_size"

        self.block_size = block_size
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.loss_fn = loss_fn or nn.CrossEntropyLoss(ignore_index=pad_token_id)

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        self.self_attention = BlockAttention(d_model, nhead, dropout)

        # To replace
        # encoder_layer = nn.TransformerEncoderLayer(
        #     d_model=d_model,
        #     nhead=nhead,
        #     dim_feedforward=dim_feedforward,
        #     dropout=dropout,
        #     batch_first=True,
        #     activation="gelu",
        #     norm_first=True,
        # )
        # self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            F.gelu,
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        # self.register_buffer(
        #     "causal_mask",
        #     torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1),
        #     persistent=False,
        # )