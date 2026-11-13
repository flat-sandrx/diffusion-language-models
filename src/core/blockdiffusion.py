"""Block diffusion language model components"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import (
    TransformerEncoder,
    TransformerEncoderLayer,
    attention_mask_key_padding,
    SinusoidalPositionEncoding,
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
        self.pos_emb = SinusoidalPositionEncoding(d_model, max_len=max_seq_len)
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

    def _check_seq_len(self, seq_len: int) -> None:
        if seq_len > self.max_seq_len:
            raise ValueError(f"sequence length {seq_len} > max_seq_len {self.max_seq_len}")
        if seq_len % self.block_size != 0:
            raise ValueError(
                f"seq_len {seq_len} must be divisible by block_size {self.block_size}"
            )

    def _embed(self, token_ids: torch.Tensor, start: int = 0) -> torch.Tensor:
        """Token + absolute position embeddings with dropout."""
        return self.drop(self.pos_emb(self.tok_emb(token_ids), start=start))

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

    def _denoise(
        self,
        noisy_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Naive BD3-LM denoise: each noisy block attends to clean K^{1:b-1} + itself.

        Assumes the encoder KV cache already holds clean K^{1:B}, V^{1:B}.
        """
        _, seq_len = noisy_ids.shape
        self._check_seq_len(seq_len)
        num_blocks = seq_len // self.block_size

        logit_blocks: list[torch.Tensor] = []
        for b in range(num_blocks):
            start = b * self.block_size
            end = start + self.block_size
            attn_mask = None
            if padding_mask is not None:
                block_padding = (
                    padding_mask[:, start:end]
                    if start == 0
                    else torch.cat(
                        [padding_mask[:, :start], padding_mask[:, start:end]],
                        dim=1,
                    )
                )
                attn_mask = block_padding[:, None, None, :].bool()

            if start == 0:
                past_kv = None
            else:
                past_kv = [
                    (layer.self_attn.cache.k[:, :, :start], layer.self_attn.cache.v[:, :, :start])
                    for layer in self.encoder.layers
                ]
            h = self.encoder(
                self._embed(noisy_ids[:, start:end], start=start),
                attn_mask=attn_mask,
                use_cache=False,
                past_kv=past_kv,
            )
            logit_blocks.append(self.lm_head(self.ln_f(h)))

        return torch.cat(logit_blocks, dim=1)

    def forward(
        self,
        input_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        return_diffusion_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Naive BD3-LM forward pass: noise blocks, cache clean KV under M_BC, denoise each block.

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

        # Precompute clean K^{1:B}, V^{1:B} with block-causal attention
        clean_attn = block_causal_mask(seq_len, self.block_size, input_ids.device)
        if padding_mask is not None:
            clean_attn = attention_mask_key_padding(clean_attn, padding_mask)

        self.encoder.init_cache(
            input_ids.shape[0],
            self.max_seq_len,
            device=input_ids.device,
            dtype=self.tok_emb.weight.dtype,
        )
        self.encoder(
            self._embed(input_ids),
            attn_mask=clean_attn,
            use_cache=True,
        )
        logits = self._denoise(noisy_ids, padding_mask=padding_mask)
        self.encoder.release_cache()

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
        Per batch: mean over sequences (Eq. 9's 1/K).
        """
        input_ids = batch["input_ids"]
        padding_mask = batch.get("attention_mask")
        logits, masked, nelbo_weight = self(
            input_ids,
            padding_mask=padding_mask,
            return_diffusion_state=True,
            **(model_kwargs or {}),
        )

        log_probs = F.log_softmax(logits, dim=-1)
        token_log_p = log_probs.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)
        # weight * log p is >= 0 in expectation (alpha' < 0, log p <= 0)
        per_token = nelbo_weight * token_log_p * masked.float()

        if padding_mask is None:
            token_mask = torch.ones_like(per_token)
        else:
            token_mask = padding_mask.float()

        # (batch,) per-sequence NELBO, then 1/K mean
        return (per_token * token_mask).sum(dim=-1).mean()

    def perplexity_from_loss(self, loss: float) -> float:
        """Per-token PPL upper bound: exp(L_BD / L)."""
        return math.exp(loss / self.max_seq_len)

    def _probs_from_logits(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Categorical over clean tokens; [MASK] gets probability 0."""
        logits = logits.clone()
        logits[..., self.mask_token_id] = float("-inf")

        if temperature == 0:
            return F.one_hot(logits.argmax(dim=-1), self.vocab_size).to(logits.dtype)

        step_logits = logits / temperature
        if top_k is not None:
            k = min(top_k, step_logits.size(-1))
            values, _ = torch.topk(step_logits, k, dim=-1)
            step_logits = step_logits.clone()
            step_logits[step_logits < values[..., -1, None]] = float("-inf")
        return F.softmax(step_logits, dim=-1)

    def _predict_block_logits(
        self,
        noisy_block: torch.Tensor,
        start: int,
    ) -> torch.Tensor:
        """Denoise one block using cached clean KV for earlier blocks."""
        if start == 0:
            past_kv = None
        else:
            past_kv = [
                (layer.self_attn.cache.k[:, :, :start], layer.self_attn.cache.v[:, :, :start])
                for layer in self.encoder.layers
            ]
        h = self.encoder(
            self._embed(noisy_block, start=start),
            attn_mask=None,
            use_cache=False,
            past_kv=past_kv,
        )
        return self.lm_head(self.ln_f(h))

    def _append_clean_kv(self, clean_block: torch.Tensor, start: int) -> None:
        """Cache clean K/V for a finished block."""
        self.encoder(
            self._embed(clean_block, start=start),
            attn_mask=None,
            use_cache=True,
        )

    def _absorbing_reverse_step(
        self,
        x_t: torch.Tensor,
        p_x0: torch.Tensor,
        alpha_t: float,
        alpha_s: float,
        *,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """One absorbing reverse step; unmasked tokens are copied through."""
        if not 0.0 <= alpha_t <= 1.0:
            raise ValueError(f"alpha_t must be in [0, 1], got {alpha_t}")
        if not 0.0 <= alpha_s <= 1.0:
            raise ValueError(f"alpha_s must be in [0, 1], got {alpha_s}")
        if alpha_s < alpha_t:
            raise ValueError(
                f"require alpha_s >= alpha_t for a reverse step, got "
                f"alpha_t={alpha_t}, alpha_s={alpha_s}"
            )

        move_t = 1.0 - alpha_t
        move_s = 1.0 - alpha_s
        if move_t <= eps:
            return x_t

        mask_prob = move_s / move_t
        q_xs = p_x0 * (1.0 - mask_prob)
        q_xs = q_xs.clone()
        q_xs[:, :, self.mask_token_id] = mask_prob

        flat = q_xs.reshape(-1, self.vocab_size)
        x_s = torch.multinomial(flat.clamp_min(0.0), num_samples=1).view_as(x_t)
        return torch.where(x_t != self.mask_token_id, x_t, x_s)

    def _sample_block(
        self,
        batch_size: int,
        start: int,
        num_steps: int,
        temperature: float,
        top_k: int | None,
        device: torch.device,
    ) -> torch.Tensor:
        """Reverse-denoise one block from all-[MASK] (Alg. 2 Sample)."""
        x = torch.full(
            (batch_size, self.block_size),
            self.mask_token_id,
            dtype=torch.long,
            device=device,
        )

        if self.noise_schedule_kind == "continuous":
            timesteps = torch.linspace(
                self.noise_omega, self.noise_beta, num_steps + 1, device=device
            )
        else:
            timesteps = torch.linspace(1.0, 0.0, num_steps + 1, device=device)

        schedule_kwargs = dict(
            beta=self.noise_beta,
            omega=self.noise_omega,
            kind=self.noise_schedule_kind,
        )

        for i in range(num_steps):
            t = float(timesteps[i].item())
            s = float(timesteps[i + 1].item())
            alpha_t = float(clipped_noise_schedule(t, **schedule_kwargs))
            alpha_s = float(clipped_noise_schedule(s, **schedule_kwargs))
            p_x0 = self._probs_from_logits(
                self._predict_block_logits(x, start),
                temperature=temperature,
                top_k=top_k,
            )
            x = self._absorbing_reverse_step(x, p_x0, alpha_t, alpha_s)

        if (x == self.mask_token_id).any():
            p_x0 = self._probs_from_logits(
                self._predict_block_logits(x, start),
                temperature=temperature,
                top_k=top_k,
            )
            flat = p_x0.reshape(-1, self.vocab_size)
            x0 = torch.multinomial(flat.clamp_min(0.0), num_samples=1).view_as(x)
            x = torch.where(x == self.mask_token_id, x0, x)

        return x

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        num_steps: int = 128,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Block diffusion sampling (Alg. 2): sample one block at a time."""
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, seq)")

        self.eval()

        batch_size, device = input_ids.shape[0], input_ids.device
        out = input_ids
        rem = out.shape[1] % self.block_size
        if rem:
            out = F.pad(out, (0, self.block_size - rem), value=self.pad_token_id)
        if out.shape[1] > self.max_seq_len:
            raise ValueError(
                f"prompt length {out.shape[1]} exceeds max_seq_len {self.max_seq_len}"
            )

        num_new_blocks = min(
            (max_new_tokens + self.block_size - 1) // self.block_size,
            (self.max_seq_len - out.shape[1]) // self.block_size,
        )

        self.encoder.init_cache(
            batch_size,
            self.max_seq_len,
            device=device,
            dtype=self.tok_emb.weight.dtype,
        )
        try:
            # Cache clean KV for the prompt
            for start in range(0, out.shape[1], self.block_size):
                self._append_clean_kv(out[:, start : start + self.block_size], start)

            for _ in range(num_new_blocks):
                start = out.shape[1]
                block = self._sample_block(
                    batch_size,
                    start,
                    num_steps=num_steps,
                    temperature=temperature,
                    top_k=top_k,
                    device=device,
                )
                self._append_clean_kv(block, start)
                out = torch.cat((out, block), dim=1)
                if eos_token_id is not None and (block == eos_token_id).any(dim=-1).all():
                    break
        finally:
            self.encoder.release_cache()

        return out
