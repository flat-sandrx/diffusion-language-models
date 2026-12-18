"""Block diffusion language model components"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .autoregressive import logits_to_probs
from .pe import RotaryPositionEncoding
from .transformer import (
    TransformerEncoder,
    TransformerEncoderLayer,
    attention_mask_key_padding,
)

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
      alpha(1) = 0  flat outside [beta, omega], linear inside:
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


def forward_process(
    input_ids: torch.Tensor,
    mask_token_id: int,
    alpha: float | torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:
    """Absorbing-mask forward process via Bernoulli masking.

    Keep each non-mask token with probability alpha, else replace with
    mask_token_id ([MASK] is absorbing). Same law as Cat(x_t; Q_bar_t x).

    Args:
        input_ids: (batch, seq) clean token ids.
        mask_token_id: absorbing mask index m.
        alpha: survival probability scalar or (batch,) per example.
        vocab_size: vocabulary size V.

    Returns:
        (batch, seq) noisy token ids x_t.
    """
    if not 0 <= mask_token_id < vocab_size:
        raise ValueError("mask_token_id must be in [0, vocab_size)")
    batch = input_ids.shape[0]
    if torch.is_tensor(alpha):
        alpha_t = alpha.to(device=input_ids.device, dtype=torch.float32)
        if alpha_t.ndim == 0:
            alpha_t = alpha_t.expand(batch)
        elif alpha_t.shape != (batch,):
            raise ValueError(f"alpha must be scalar or shape {(batch,)}, got {tuple(alpha_t.shape)}")
        if not bool(((alpha_t >= 0.0) & (alpha_t <= 1.0)).all()):
            raise ValueError("alpha must be in [0, 1]")
    else:
        alpha_f = float(alpha)
        if not 0.0 <= alpha_f <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha_f}")
        alpha_t = torch.full((batch,), alpha_f, device=input_ids.device)

    keep = torch.rand(input_ids.shape, device=input_ids.device) < alpha_t.unsqueeze(1)
    already_mask = input_ids == mask_token_id
    return torch.where(keep | already_mask, input_ids, torch.full_like(input_ids, mask_token_id))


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


def block_diagonal_mask(
    seq_len: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Block-diagonal mask M_BD: attend only within the same block (True = attend)."""
    positions = torch.arange(seq_len, device=device)
    block_ids = positions // block_size
    return block_ids[None, :] == block_ids[:, None]


def offset_block_causal_mask(
    seq_len: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Offset block-causal mask M_OBC: attend only to earlier blocks (True = attend).

    For query position i and key j: True iff block(j) < block(i).
    Used so noisy block b can see clean context x^{<b}.
    """
    positions = torch.arange(seq_len, device=device)
    block_ids = positions // block_size
    return block_ids[None, :] < block_ids[:, None]


def bd3_full_attention_mask(
    seq_len: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Specialized BD3 training mask M_full on concat(x_t, x).

    Layout (True = attend)::

        [[ M_BD , M_OBC ],
         [  0   , M_BC  ]]

    - M_BD:  noisy tokens attend within their own block
    - M_OBC: noisy block b attends to clean tokens in blocks < b
    - M_BC:  clean tokens use block-causal self-attention
    - bottom-left: clean never attends to noisy
    """
    m_bd = block_diagonal_mask(seq_len, block_size, device)
    m_obc = offset_block_causal_mask(seq_len, block_size, device)
    m_bc = block_causal_mask(seq_len, block_size, device)

    full = torch.zeros(2 * seq_len, 2 * seq_len, dtype=torch.bool, device=device)
    full[:seq_len, :seq_len] = m_bd
    full[:seq_len, seq_len:] = m_obc
    full[seq_len:, seq_len:] = m_bc
    return full


def _sample_categorical(categorical_probs: torch.Tensor) -> torch.Tensor:
    """Gumbel-max categorical sample: ``argmax(p / -log U)`` in float64."""
    probs = categorical_probs.to(dtype=torch.float64)
    gumbel_norm = 1e-10 - (torch.rand_like(probs) + 1e-10).log()
    return (probs / gumbel_norm).argmax(dim=-1)


def _nucleus_sample(p_x0: torch.Tensor, top_p: float | None) -> torch.Tensor:
    """Nucleus sampling on ``p(x0 | x)``.

    Keep tokens while their cumulative mass is at most ``top_p``. The mode
    stays, so the token that crosses ``top_p`` is dropped, then the kept
    mass is renormalized. None or 1 leaves the distribution unchanged.
    """
    if top_p is None or top_p == 1.0:
        return p_x0
    if not 0.0 < top_p < 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    sorted_probs, sorted_indices = p_x0.sort(dim=-1, descending=True)
    cum_probs = sorted_probs.cumsum(dim=-1)
    nucleus_mask = (cum_probs <= top_p).clone()
    nucleus_mask[..., 0] = True
    kept = sorted_probs * nucleus_mask.to(dtype=sorted_probs.dtype)
    filtered = torch.zeros_like(p_x0).scatter_(-1, sorted_indices, kept)
    return filtered / filtered.sum(dim=-1, keepdim=True)


class BlockDiffusionTransformer(nn.Module):
    """Block Diffusion Transformer."""

    def __init__(
        self,
        block_size: int,
        vocab_size: int,
        pad_token_id: int,
        mask_token_id: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        activation: str | Callable[[torch.Tensor], torch.Tensor] = "gelu",
        norm_first: bool = True,
        noise_beta: float = 0.3,
        noise_omega: float = 0.8,
        noise_schedule_kind: ClippedScheduleKind = "uniform",
        weight_tying: bool = False,
    ):
        super().__init__()

        assert max_seq_len % block_size == 0, "max_seq_len must be divisible by block_size"
        if noise_schedule_kind not in ("uniform", "continuous"):
            raise ValueError(
                f"noise_schedule_kind must be 'uniform' or 'continuous', got {noise_schedule_kind!r}"
            )
        if not 0 <= pad_token_id < vocab_size:
            raise ValueError(f"pad_token_id must be in [0, vocab_size), got {pad_token_id}")
        if not 0 <= mask_token_id < vocab_size:
            raise ValueError(f"mask_token_id must be in [0, vocab_size), got {mask_token_id}")
        if pad_token_id == mask_token_id:
            raise ValueError("pad_token_id and mask_token_id must differ")

        self.block_size = block_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.mask_token_id = mask_token_id
        self.noise_beta = noise_beta
        self.noise_omega = noise_omega
        self.noise_schedule_kind = noise_schedule_kind
        self.weight_tying = weight_tying

        self.tok_emb = nn.Embedding(self.vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_emb = RotaryPositionEncoding(d_model // nhead, max_seq_len)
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
        self.lm_head = nn.Linear(d_model, self.vocab_size, bias=False)
        # One matrix, registered on both modules. parameters() yields it once.
        if weight_tying:
            self.lm_head.weight = self.tok_emb.weight
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        if not weight_tying:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.tok_emb.weight[self.pad_token_id].zero_()

    def _check_seq_len(self, seq_len: int) -> None:
        if seq_len > self.max_seq_len:
            raise ValueError(f"sequence length {seq_len} > max_seq_len {self.max_seq_len}")
        if seq_len % self.block_size != 0:
            raise ValueError(
                f"seq_len {seq_len} must be divisible by block_size {self.block_size}"
            )

    def _embed(self, token_ids: torch.Tensor, start: int = 0) -> torch.Tensor:
        """Token + position embeddings with dropout."""
        return self.drop(self.pos_emb(self.tok_emb(token_ids), start=start))

    def _embed_pair(
        self,
        noisy_ids: torch.Tensor,
        clean_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Embed concat(x_t, x) with shared absolute positions 0..L-1 on both halves."""
        return torch.cat([self._embed(noisy_ids, start=0), self._embed(clean_ids, start=0)], dim=1)

    def _noise_blocks(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample per-example, per-block times and apply the Q_bar_t forward process.

        Returns:
            noisy_ids: (batch, seq) tokens after absorbing noise.
            masked: (batch, seq) True where the forward process produced [MASK].
            nelbo_weight: (batch, seq) per-token alpha' / (1 - alpha) for each
                example's sampled noise level (broadcast across the block).
        """
        batch, seq_len = input_ids.shape
        num_blocks = seq_len // self.block_size
        noisy_ids = input_ids.clone()
        nelbo_weight = torch.empty(batch, seq_len, device=input_ids.device)

        for b in range(num_blocks):
            start = b * self.block_size
            end = start + self.block_size
            # Independent t ~ U[0, 1] per sequence (shared across tokens in the block)
            t = torch.rand(batch, device=input_ids.device)
            alpha = clipped_noise_schedule(
                t,
                beta=self.noise_beta,
                omega=self.noise_omega,
                kind=self.noise_schedule_kind,
            )
            weight = clipped_nelbo_weight(
                t,
                beta=self.noise_beta,
                omega=self.noise_omega,
                kind=self.noise_schedule_kind,
            )
            noisy_ids[:, start:end] = forward_process(
                input_ids[:, start:end],
                self.mask_token_id,
                alpha,
                self.vocab_size,
            )
            nelbo_weight[:, start:end] = weight.unsqueeze(1)

        masked = noisy_ids == self.mask_token_id
        return noisy_ids, masked, nelbo_weight

    def forward(
        self,
        input_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        return_diffusion_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized BD3-LM training forward (Suppl. B.6).

        Noise blocks, concatenate x_t and x, run one encoder pass under M_full,
        and read logits from the noisy half only.

        Args:
            input_ids: (batch, seq) clean token ids (seq % block_size == 0).
            padding_mask: optional (batch, seq) mask (1 = valid / non-pad token).
            return_diffusion_state: if True, also return masked positions and NELBO weights.

        Returns:
            logits: (batch, seq, vocab) denoising predictions for x_t.
            masked: (batch, seq) bool, only if return_diffusion_state is True.
            nelbo_weight: (batch, seq) alpha' / (1 - alpha), only if
                return_diffusion_state is True.
        """
        _, seq_len = input_ids.shape
        self._check_seq_len(seq_len)

        noisy_ids, masked, nelbo_weight = self._noise_blocks(input_ids)

        attn = bd3_full_attention_mask(seq_len, self.block_size, input_ids.device)
        if padding_mask is not None:
            full_padding = torch.cat([padding_mask, padding_mask], dim=1)
            attn = attention_mask_key_padding(attn, full_padding)

        idx = torch.arange(seq_len, device=input_ids.device)
        h = self.encoder(
            self._embed_pair(noisy_ids, input_ids),
            attn_mask=attn,
            use_cache=False,
            qk_encoder=self.pos_emb.encode_qk,
            pos=torch.cat((idx, idx)),
        )
        logits = self.lm_head(self.ln_f(h[:, :seq_len]))

        if return_diffusion_state:
            return logits, masked, nelbo_weight
        return logits

    def compute_loss(
        self,
        batch: Mapping[str, torch.Tensor],
        model_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """BD3-LM NELBO: weighted masked log-likelihood under the clipped schedule.

        Per sequence: sum weighted log-probs over masked, non-pad tokens (Eq. 8).
        Per batch: mean over sequences (Eq. 9's 1/K), then divide by mean valid
        length so the returned scalar is the pad-aware rate
        """
        input_ids = batch["input_ids"]
        padding_mask = batch.get("attention_mask")
        logits, masked, nelbo_weight = self(
            input_ids,
            padding_mask=padding_mask,
            return_diffusion_state=True,
            **(model_kwargs or {}),
        )

        # SUBS: [MASK] is not a clean token, so the tied mask row gets no loss gradient.
        logits = self._suppress_mask_logit(logits)
        log_probs = F.log_softmax(logits, dim=-1)
        token_log_p = log_probs.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)
        # weight * log p is >= 0 in expectation (alpha' < 0, log p <= 0)
        per_token = nelbo_weight * token_log_p * masked.float()

        if padding_mask is None:
            token_mask = torch.ones_like(per_token)
        else:
            token_mask = padding_mask.float()

        seq_nelbo = (per_token * token_mask).sum(dim=-1)  # Eq. 8
        mean_nelbo = seq_nelbo.mean()  # Eq. 9
        mean_len = token_mask.sum(dim=-1).mean().clamp_min(1.0)
        return mean_nelbo / mean_len

    def perplexity_from_loss(self, loss: float) -> float:
        """Pad-aware NELBO PPL: exp(sum L_NELBO / sum L_j)."""
        return math.exp(loss)

    def _suppress_mask_logit(self, logits: torch.Tensor) -> torch.Tensor:
        """SUBS: set the [MASK] logit to -inf. Out of place, so autograd keeps the other rows."""
        return logits.masked_fill(
            torch.arange(logits.size(-1), device=logits.device) == self.mask_token_id,
            float("-inf"),
        )

    def _probs_from_logits(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> torch.Tensor:
        """SUBS parameterization over content tokens. [MASK] and pad are excluded.

        Temperature and top-k scale the logits, then :func:`_nucleus_sample`.
        """
        logits = self._suppress_mask_logit(logits)
        logits = logits.masked_fill(
            torch.arange(logits.size(-1), device=logits.device) == self.pad_token_id,
            float("-inf"),
        )
        probs = logits_to_probs(logits, temperature, top_k, top_p=None)
        return _nucleus_sample(probs, top_p)

    def _predict_block_logits(
        self,
        noisy_block: torch.Tensor,
        start: int,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Denoise one block using cached clean KV for earlier blocks.

        rows: optional 1-D long index into the cached batch. noisy_block must
        already be that subset. Ignored when start == 0 (there is no prefix).
        """
        if start == 0:
            past_kv = None
        else:
            if rows is None:
                k_rows = slice(None)
            else:
                if rows.ndim != 1 or noisy_block.shape[0] != rows.shape[0]:
                    raise ValueError(
                        "rows must be a 1-D index with one entry per noisy_block row, "
                        f"got rows {tuple(rows.shape)} and batch {noisy_block.shape[0]}"
                    )
                k_rows = rows
            past_kv = [
                (
                    layer.self_attn.cache.k[k_rows, :, :start],
                    layer.self_attn.cache.v[k_rows, :, :start],
                )
                for layer in self.encoder.layers
            ]
        h = self.encoder(
            self._embed(noisy_block, start=start),
            attn_mask=None,
            use_cache=False,
            past_kv=past_kv,
            qk_encoder=self.pos_emb.encode_qk,
        )
        return self.lm_head(self.ln_f(h))

    def _append_clean_kv(self, clean_block: torch.Tensor, start: int) -> None:
        """Cache clean K/V for a finished block."""
        self.encoder(
            self._embed(clean_block, start=start),
            attn_mask=None,
            use_cache=True,
            qk_encoder=self.pos_emb.encode_qk,
        )

    def _first_hitting_update(self, x: torch.Tensor, p_x0: torch.Tensor) -> torch.Tensor:
        """First-hitting update: unmask one position per row.

        Draw a clean token at every position from ``p_x0``, then write one
        uniformly chosen masked index. Tokens that are not [MASK] stay fixed.
        Each row picks its own index, so mask counts may differ in the batch.
        """
        proposal = _sample_categorical(p_x0)
        masked = x == self.mask_token_id
        counts = masked.sum(dim=-1)
        active = counts > 0
        if not bool(active.any()):
            return x
        weights = masked.to(dtype=torch.float32)
        if not bool(active.all()):
            weights = weights.clone()
            weights[~active] = 0
            weights[~active, 0] = 1
        chosen = torch.multinomial(weights, num_samples=1)
        pick = torch.zeros_like(masked).scatter_(1, chosen, True)
        pick = pick & active.unsqueeze(1)
        return torch.where(pick, proposal, x)

    def _block_probs(
        self,
        x: torch.Tensor,
        start: int,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """p(x0 | x) for a block, optionally on a batch-row subset."""
        block = x if rows is None else x[rows]
        return self._probs_from_logits(
            self._predict_block_logits(block, start, rows=rows),
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

    def _sample_block(
        self,
        batch_size: int,
        start: int,
        num_steps: int,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
        device: torch.device,
        initial: torch.Tensor | None = None,
        block_size: int | None = None,
    ) -> torch.Tensor:
        """First-hitting sampler for one block: one masked position per step.

        ``initial`` is a ``(batch, block_size)`` block whose non-mask tokens
        stay fixed. Without it the block starts as all [MASK]. ``block_size``
        defaults to the trained size.

        ``p(x0 | x)`` is cached until that row changes and still contains
        [MASK]. The loop stops when the block is clean or ``num_steps`` writes
        are done. Any mask left over is returned as [MASK].
        """
        if block_size is None:
            block_size = self.block_size
        if initial is None:
            x = torch.full(
                (batch_size, block_size),
                self.mask_token_id,
                dtype=torch.long,
                device=device,
            )
        else:
            if initial.shape != (batch_size, block_size):
                raise ValueError(
                    f"initial block must have shape {(batch_size, block_size)}, "
                    f"got {tuple(initial.shape)}"
                )
            x = initial.to(device=device)

        p_x0 = self._block_probs(x, start, temperature, top_k, top_p)

        for _ in range(num_steps):
            if not (x == self.mask_token_id).any():
                break
            x_next = self._first_hitting_update(x, p_x0)
            changed = (x_next != x).any(dim=-1)
            x = x_next
            need = changed & (x == self.mask_token_id).any(dim=-1)
            if need.any():
                idx = need.nonzero(as_tuple=True)[0]
                p_x0 = p_x0.clone()
                p_x0[idx] = self._block_probs(x, start, temperature, top_k, top_p, rows=idx)

        return x

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        num_steps: int = 128,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        block_size: int | None = None,
    ) -> torch.Tensor:
        """First-hitting block diffusion sampling, one block at a time.

        Each step draws ``p(x0 | x)`` and writes one masked position. The
        block stops once it is clean. ``num_steps`` caps those writes, so it
        must cover every masked token or [MASK] remains.

        Nucleus sampling (``top_p``) keeps tokens while cumulative mass is at
        most ``top_p``, always keeps the mode, and drops the crossing token.
        Temperature and ``top_k`` scale the logits before that filter.

        ``block_size`` defaults to the trained size and applies only to this
        call. A prompt that does not fill its last block keeps those tokens
        fixed and denoises the rest. No pad ids are inserted.
        """
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, seq)")
        if block_size is None:
            block_size = self.block_size
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if block_size > self.max_seq_len:
            raise ValueError(
                f"block_size {block_size} exceeds max_seq_len {self.max_seq_len}"
            )
        if block_size != self.block_size:
            warnings.warn(
                f"generating with block_size {block_size}; "
                f"the model was trained with block_size {self.block_size}",
                stacklevel=2,
            )
        if input_ids.shape[1] > self.max_seq_len:
            raise ValueError(
                f"prompt length {input_ids.shape[1]} exceeds max_seq_len {self.max_seq_len}"
            )

        self.eval()

        batch_size, device = input_ids.shape[0], input_ids.device
        prompt = input_ids
        prompt_len = prompt.shape[1]
        aligned = (prompt_len // block_size) * block_size

        def hit_eos(tokens: torch.Tensor) -> bool:
            if eos_token_id is None or tokens.numel() == 0:
                return False
            return bool((tokens == eos_token_id).any(dim=-1).all())

        self.encoder.init_cache(
            batch_size,
            self.max_seq_len,
            device=device,
            dtype=self.tok_emb.weight.dtype,
        )
        try:
            for start in range(0, aligned, block_size):
                self._append_clean_kv(prompt[:, start : start + block_size], start)

            out = prompt
            if max_new_tokens == 0:
                return out

            if aligned < prompt_len:
                if aligned + block_size > self.max_seq_len:
                    raise ValueError(
                        f"block_size {block_size} does not fit after position {aligned} "
                        f"(max_seq_len {self.max_seq_len})"
                    )
                start = aligned
                initial = prompt.new_full((batch_size, block_size), self.mask_token_id)
                initial[:, : prompt_len - aligned] = prompt[:, aligned:]
                block = self._sample_block(
                    batch_size,
                    start,
                    num_steps=num_steps,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    device=device,
                    initial=initial,
                    block_size=block_size,
                )
                self._append_clean_kv(block, start)
                out = torch.cat((prompt, block[:, prompt_len - aligned :]), dim=1)
                if hit_eos(block[:, prompt_len - aligned :]):
                    return out[:, : prompt_len + max_new_tokens]

            while (
                out.shape[1] - prompt_len < max_new_tokens
                and out.shape[1] + block_size <= self.max_seq_len
            ):
                start = out.shape[1]
                block = self._sample_block(
                    batch_size,
                    start,
                    num_steps=num_steps,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    device=device,
                    block_size=block_size,
                )
                self._append_clean_kv(block, start)
                out = torch.cat((out, block), dim=1)
                if hit_eos(block):
                    break
        finally:
            self.encoder.release_cache()

        return out[:, : prompt_len + max_new_tokens]

    @torch.no_grad()
    def infill(
        self,
        input_ids: torch.Tensor,
        mask: torch.Tensor,
        num_steps: int = 128,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> torch.Tensor:
        """Fill positions where ``mask`` is True, inside a single block.

        Tokens in earlier blocks are cached as clean context. Tokens in later
        blocks are copied to the output and never attended, because attention
        is block-causal. A mask that is True in more than one block raises.
        """
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, seq)")
        if mask.shape != input_ids.shape:
            raise ValueError(
                f"mask shape {tuple(mask.shape)} must match input_ids {tuple(input_ids.shape)}"
            )
        hidden = mask.bool()
        if not hidden.any():
            return input_ids

        self._check_seq_len(input_ids.shape[1])
        positions = hidden.nonzero(as_tuple=False)
        block_ids = torch.unique(positions[:, 1] // self.block_size)
        if block_ids.numel() != 1:
            raise ValueError(
                "masked positions must lie in a single block; "
                "block-causal attention cannot infill across blocks"
            )

        self.eval()
        batch_size, device = input_ids.shape[0], input_ids.device
        start = int(block_ids[0].item()) * self.block_size
        end = start + self.block_size
        block = input_ids[:, start:end].clone()
        block = torch.where(hidden[:, start:end], self.mask_token_id, block)

        self.encoder.init_cache(
            batch_size,
            self.max_seq_len,
            device=device,
            dtype=self.tok_emb.weight.dtype,
        )
        try:
            for prefix in range(0, start, self.block_size):
                self._append_clean_kv(input_ids[:, prefix : prefix + self.block_size], prefix)
            filled = self._sample_block(
                batch_size,
                start,
                num_steps=num_steps,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                device=device,
                initial=block,
            )
        finally:
            self.encoder.release_cache()

        out = input_ids.clone()
        out[:, start:end] = filled
        return out
