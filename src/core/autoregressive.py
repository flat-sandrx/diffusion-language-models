"""Autoregressive Transformer language model."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


class ARTransformer(nn.Module):
    """Autoregressive Transformer"""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        activation: str | Callable[[torch.Tensor], torch.Tensor] = "gelu",
        norm_first: bool = False,
        pad_token_id: int = 0,
        loss_fn: nn.Module | None = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.loss_fn = loss_fn or nn.CrossEntropyLoss(ignore_index=pad_token_id)

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation=activation,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1),
            persistent=False,
        )

    def forward(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
        src_is_causal: bool | None = None,
    ):
        """
        Args:
            src: (batch_size, seq_len) token ids
            src_mask: optional attention mask passed to TransformerEncoder
            src_key_padding_mask: (batch_size, seq_len) True = ignore position
            src_is_causal: causal hint for TransformerEncoder (default True when src_mask is None)
        Returns:
            logits: (batch_size, seq_len, vocab_size)
        """
        seq_len = src.shape[1]
        if seq_len > self.max_seq_len:
            raise ValueError(f"sequence length {seq_len} > max_seq_len {self.max_seq_len}")

        positions = torch.arange(seq_len, device=src.device).unsqueeze(0)
        x = self.drop(self.tok_emb(src) + self.pos_emb(positions))

        if src_mask is None and src_is_causal is None:
            src_mask = self.causal_mask[:seq_len, :seq_len]
            src_is_causal = True

        x = self.encoder(
            x,
            mask=src_mask,
            src_key_padding_mask=src_key_padding_mask,
            is_causal=src_is_causal,
        )
        return self.lm_head(self.ln_f(x))

    def compute_loss(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """AR training objective: next-token CE on batch["input_ids"]."""
        input_ids = batch["input_ids"]
        src_key_padding_mask = batch.get("src_key_padding_mask")
        if src_key_padding_mask is None and "attention_mask" in batch:
            src_key_padding_mask = ~batch["attention_mask"].bool()

        logits = self(
            src=input_ids,
            src_mask=batch.get("src_mask"),
            src_key_padding_mask=src_key_padding_mask,
            src_is_causal=batch.get("src_is_causal"),
        )
        shift_logits = logits[:, :-1, :].contiguous()
        shift_src = input_ids[:, 1:].contiguous()
        return self.loss_fn(
            shift_logits.view(-1, self.vocab_size),
            shift_src.view(-1),
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = None,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        if temperature < 0:
            raise ValueError("temperature must be non-negative")

        self.eval()

        for _ in range(max_new_tokens):
            idx_cond = input_ids[:, -self.max_seq_len:]
            logits = self(idx_cond)[:, -1, :]

            if temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature

                if top_k is not None:
                    values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < values[:, [-1]]] = float("-inf")

                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            input_ids = torch.cat((input_ids, next_id), dim=1)

            if eos_token_id is not None and (next_id == eos_token_id).all():
                break

        return input_ids
