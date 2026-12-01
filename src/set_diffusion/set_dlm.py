"""Set diffusion language model built on the shared Transformer encoder."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from core.autoregressive import sample_logits
from core.pe import RotaryPositionEncoding
from core.transformer import TransformerEncoder, TransformerEncoderLayer

from .set_diffusion import (
    attention_mask_builder,
    input_builder,
    order_sampler,
    set_diffusion_loss,
)


class SetDLM(nn.Module):
    def __init__(self, vocab_size: int, d: int = 256, h: int = 4,
                 n_layers: int = 4, max_pos: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_pos = max_pos
        # +1 for [MASK]
        self.emb = nn.Embedding(vocab_size + 1, d)
        self.pos_emb = RotaryPositionEncoding(d // h, max_pos)
        layer = TransformerEncoderLayer(
            d_model=d,
            nhead=h,
            dim_feedforward=4 * d,
            dropout=dropout,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = TransformerEncoder(layer, num_layers=n_layers)
        # final norm before the head
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)

    def forward(self, inputs, position_ids, mask):
        # inputs: (B, T) ids, position_ids: (B, T), mask: (T, T) bool
        # (B, T, D)
        # positions are those of the original sequence, not of the (permuted) input
        x = self.encoder(
            self.pos_emb(self.emb(inputs)),
            attn_mask=mask,
            qk_encoder=self.pos_emb.encode_qk,
            pos=position_ids,
        )
        # (B, T, vocab_size)
        return self.head(self.norm(x))

    def compute_loss(
        self,
        batch: Mapping[str, torch.Tensor],
        model_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Set diffusion objective on batch["input_ids"]; needs w, k and mask_id in model_kwargs."""
        w, k, mask_id = (model_kwargs or {})["w"], model_kwargs["k"], model_kwargs["mask_id"]
        x = batch["input_ids"]
        order = order_sampler(*x.shape, w, k).to(x.device)
        inputs, targets, pos = input_builder(x, order, mask_id)
        L = x.size(1)
        mask = attention_mask_builder(L).to(x.device)
        return set_diffusion_loss(self(inputs, pos, mask), targets)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int | None = None,
        callback=None,
    ) -> torch.Tensor:
        """Extend (B, t) prompt ids left to right, one token per step, with a KV cache.

        Same layout as training with the identity order: the content half is causal,
        so its K/V are cached once. The query for position t attends the cached
        content plus itself, without being written to the cache. Once the context
        reaches max_pos it slides over the last max_pos - 1 ids; RoPE positions
        shift with the window, so the cache is rebuilt at every step from then on.

        callback, if given, is called with the (B, t + n) ids after each new token.
        """
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        self.eval()
        self.encoder.init_cache(input_ids.size(0), self.max_pos, device=input_ids.device,
                                dtype=self.emb.weight.dtype)
        try:
            return self._generate_cached(input_ids, max_new_tokens, temperature, top_k, callback)
        finally:
            self.encoder.release_cache()

    def _generate_cached(self, input_ids, max_new_tokens, temperature, top_k, callback=None):
        L, B, dev = self.max_pos, input_ids.size(0), input_ids.device
        encode_qk = self.pos_emb.encode_qk
        cached_start = 0
        for _ in range(max_new_tokens):
            start = max(0, input_ids.size(1) - (L - 1))
            if start != cached_start:
                self.encoder.reset_cache()
                cached_start = start
            window = input_ids[:, start:]
            c, t = self.encoder.cache_len, window.size(1)

            # content tokens not yet cached: attend to all cached keys, causal among themselves
            if c < t:
                n = t - c
                mask = torch.cat((torch.ones(n, c, dtype=torch.bool, device=dev),
                                  torch.tril(torch.ones(n, n, dtype=torch.bool, device=dev))), dim=1)
                self.encoder(
                    self.pos_emb(self.emb(window[:, c:])),
                    attn_mask=mask,
                    use_cache=True,
                    qk_encoder=encode_qk,
                )

            # query at position t: sees the cached content and itself
            q = torch.full((B, 1), self.vocab_size, dtype=torch.long, device=dev)
            past = [layer.self_attn.cache.view() for layer in self.encoder.layers]
            x = self.encoder(
                self.pos_emb(self.emb(q)),
                use_cache=False,
                past_kv=past,
                qk_encoder=encode_qk,
            )
            logits = self.head(self.norm(x))[:, 0]
            input_ids = torch.cat((input_ids, sample_logits(logits, temperature, top_k)), dim=1)
            if callback is not None:
                callback(input_ids)
        return input_ids
