"""Autoregressive Transformer language model."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pe import RotaryPositionEncoding
from .transformer import (
    TransformerEncoder,
    TransformerEncoderLayer,
    attention_mask_key_padding,
)


def logits_to_probs(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Softmax over the last dim.

    temperature 0 is a one-hot argmax. top_k keeps the k largest logits.
    top_p is nucleus sampling: keep the smallest high-probability set whose
    mass reaches top_p, applied after top_k.
    """
    if temperature == 0:
        return F.one_hot(logits.argmax(dim=-1), logits.size(-1)).to(dtype=logits.dtype)
    if top_p is not None and not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    step_logits = logits / temperature
    if top_k is not None:
        k = min(top_k, step_logits.size(-1))
        threshold = torch.topk(step_logits, k, dim=-1).values[..., -1, None]
        step_logits = step_logits.masked_fill(step_logits < threshold, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(step_logits, descending=True, dim=-1)
        cumulative = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        # Drop tokens strictly after the one that crosses top_p, and always keep the mode.
        drop = cumulative > top_p
        drop[..., 1:] = drop[..., :-1].clone()
        drop[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        step_logits = torch.empty_like(sorted_logits).scatter_(-1, sorted_idx, sorted_logits)
    return F.softmax(step_logits, dim=-1)


def sample_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Sample one token id per row of (batch_size, vocab_size) logits; returns (batch_size, 1)."""
    return torch.multinomial(logits_to_probs(logits, temperature, top_k, top_p), num_samples=1)


class ARTransformer(nn.Module):
    """Autoregressive Transformer"""

    def __init__(
        self,
        vocab_size: int,
        pad_token_id: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        activation: str | Callable[[torch.Tensor], torch.Tensor] = "gelu",
        norm_first: bool = True,
        loss_fn: nn.Module | None = None,
        weight_tying: bool = False,
    ):
        super().__init__()
        if not 0 <= pad_token_id < vocab_size:
            raise ValueError(f"pad_token_id must be in [0, vocab_size), got {pad_token_id}")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.weight_tying = weight_tying
        self.loss_fn = loss_fn or nn.CrossEntropyLoss(ignore_index=pad_token_id)

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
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
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # One matrix, registered on both modules. parameters() yields it once.
        if weight_tying:
            self.lm_head.weight = self.tok_emb.weight
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        if not weight_tying:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.tok_emb.weight[self.pad_token_id].zero_()

        # True = attend (SDPA convention)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool)),
            persistent=False,
        )

    def _embed(self, token_ids: torch.Tensor, start: int = 0) -> torch.Tensor:
        """Token + position embeddings with dropout."""
        return self.drop(self.pos_emb(self.tok_emb(token_ids), start=start))

    def forward(
        self,
        src: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            src: (batch_size, seq_len) token ids
            padding_mask: optional (batch, seq) mask (1/True = non-pad). Combined
                with a causal mask on prefill (past_len == 0); ignored on
                cached decode steps (q_len typically 1, no pad in the prompt
                path used by generate).
            use_cache: if True, attend to the cache and append new K/V
                (requires encoder.init_cache first)
        Returns:
            logits: (batch_size, seq_len, vocab_size)
        """
        seq_len = src.shape[1]
        past_len = self.encoder.cache_len
        total_len = past_len + seq_len
        if total_len > self.max_seq_len:
            raise ValueError(f"sequence length {total_len} > max_seq_len {self.max_seq_len}")

        attn_mask = None
        if past_len == 0:
            # (L, S) causal; optionally AND (B, 1, 1, S) non-pad keys → (B, 1, L, S)
            attn_mask = self.causal_mask[:seq_len, :seq_len]
            if padding_mask is not None:
                attn_mask = attention_mask_key_padding(attn_mask, padding_mask)

        x = self.encoder(
            self._embed(src, start=past_len),
            attn_mask=attn_mask,
            use_cache=use_cache,
            qk_encoder=self.pos_emb.encode_qk,
        )
        return self.lm_head(self.ln_f(x))

    def compute_loss(
        self,
        batch: Mapping[str, torch.Tensor],
        model_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """AR training objective: next-token CE on batch["input_ids"]."""
        self.encoder.release_cache()
        input_ids = batch["input_ids"]
        padding_mask = batch.get("attention_mask")

        logits = self(
            src=input_ids,
            padding_mask=padding_mask,
            **(model_kwargs or {}),
        )
        shift_logits = logits[:, :-1, :].contiguous()
        shift_src = input_ids[:, 1:].contiguous()
        return self.loss_fn(
            shift_logits.view(-1, self.vocab_size),
            shift_src.view(-1),
        )

    def perplexity_from_loss(self, loss: float) -> float:
        """Per-token perplexity; AR loss is already mean NLL."""
        return math.exp(loss)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        if temperature < 0:
            raise ValueError("temperature must be non-negative")

        self.eval()
        self.encoder.init_cache(
            input_ids.shape[0],
            self.max_seq_len,
            device=input_ids.device,
            dtype=self.tok_emb.weight.dtype,
        )

        logits = self(input_ids, use_cache=True)[:, -1, :]

        for _ in range(max_new_tokens):
            if input_ids.shape[1] >= self.max_seq_len:
                break

            next_id = sample_logits(logits, temperature, top_k, top_p)

            input_ids = torch.cat((input_ids, next_id), dim=1)
            if eos_token_id is not None and (next_id == eos_token_id).all():
                break
            if input_ids.shape[1] >= self.max_seq_len:
                break

            logits = self(next_id, use_cache=True)[:, -1, :]

        self.encoder.release_cache()

        return input_ids

