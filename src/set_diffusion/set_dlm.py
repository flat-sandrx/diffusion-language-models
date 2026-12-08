"""Set diffusion language model built on the shared Transformer encoder."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from core.autoregressive import sample_logits
from core.pe import RotaryPositionEncoding
from core.transformer import (
    TransformerEncoder,
    TransformerEncoderLayer,
    attention_mask_key_padding,
)

from .set_diffusion import (
    attention_mask_builder,
    input_builder,
    order_sampler,
    set_diffusion_loss,
)


class SetDLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_token_id: int,
        mask_token_id: int,
        d: int = 256,
        h: int = 4,
        n_layers: int = 4,
        max_pos: int = 1024,
        dropout: float = 0.1,
        norm_first: bool = True,
        weight_tying: bool = False,
    ):
        super().__init__()
        if not 0 <= pad_token_id < vocab_size:
            raise ValueError(f"pad_token_id must be in [0, vocab_size), got {pad_token_id}")
        if not 0 <= mask_token_id < vocab_size:
            raise ValueError(f"mask_token_id must be in [0, vocab_size), got {mask_token_id}")
        if pad_token_id == mask_token_id:
            raise ValueError("pad_token_id and mask_token_id must differ")

        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.mask_token_id = mask_token_id
        self.max_pos = max_pos
        self.weight_tying = weight_tying
        self.emb = nn.Embedding(vocab_size, d, padding_idx=pad_token_id)
        self.pos_emb = RotaryPositionEncoding(d // h, max_pos)
        layer = TransformerEncoderLayer(
            d_model=d,
            nhead=h,
            dim_feedforward=4 * d,
            dropout=dropout,
            activation="gelu",
            norm_first=norm_first,
        )
        self.encoder = TransformerEncoder(layer, num_layers=n_layers)
        # final norm before the head
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        # One matrix, registered on both modules. parameters() yields it once.
        if weight_tying:
            self.head.weight = self.emb.weight
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        if not weight_tying:
            nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.emb.weight[self.pad_token_id].zero_()

    def forward(self, inputs, position_ids, mask):
        # inputs: (B, T) ids, position_ids: (B, T)
        # mask: (T, T) or (B, 1, T, T) bool (True = attend)
        # positions are those of the original sequence, not of the (permuted) input
        x = self.encoder(self.emb(inputs), attn_mask=mask, qk_encoder=self.pos_emb.encode_qk, pos=position_ids)
        # (B, T, vocab_size)
        return self.head(self.norm(x))

    def _suppress_mask_logit(self, logits: torch.Tensor) -> torch.Tensor:
        """Set the [MASK] logit to -inf. Out of place, so autograd keeps the other rows."""
        return logits.masked_fill(
            torch.arange(logits.size(-1), device=logits.device) == self.mask_token_id,
            float("-inf"),
        )

    def compute_loss(
        self,
        batch: Mapping[str, torch.Tensor],
        model_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Set diffusion objective on batch["input_ids"]; needs w, k and mask_id in model_kwargs."""
        w, k, mask_id = (model_kwargs or {})["w"], model_kwargs["k"], model_kwargs["mask_id"]
        x = batch["input_ids"]
        B, L = x.shape
        padding_mask = batch.get("attention_mask")
        if padding_mask is None:
            padding_mask = torch.ones(B, L, dtype=torch.bool, device=x.device)
        else:
            padding_mask = padding_mask.bool().to(x.device)

        order = order_sampler(B, L, w, k).to(x.device)
        inputs, targets, pos = input_builder(x, order, mask_id)
        # (B, L) non-pad flags in reveal order used for loss and key padding
        valid = padding_mask.gather(1, order)
        attn = attention_mask_builder(L).to(x.device)
        # content and query halves share the same underlying positions
        key_valid = torch.cat((valid, valid), dim=1)
        attn = attention_mask_key_padding(attn, key_valid)
        # [MASK] is the query token, not a target, so it gets no loss gradient.
        logits = self._suppress_mask_logit(self(inputs, pos, attn))
        return set_diffusion_loss(logits, targets, token_mask=valid)

    def perplexity_from_loss(self, loss: float) -> float:
        """exp of the mean masked-position NLL."""
        return math.exp(loss)

    @torch.no_grad()
    def generate_window(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        window: int = 16,
        parallel: int = 4,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        callback=None,
    ) -> torch.Tensor:
        """Sliding-window sampling of a single (1, t) prompt, several tokens per step.

        The window holds the first `window` positions from the first unrevealed one; every
        unrevealed position in it can be predicted. Each step queries all of them in one
        pass (each query sees the revealed tokens and itself, never the other queries, as in
        training), samples a token for each and keeps the `parallel` most confident ones.
        Tokens are revealed in the order they are kept, like the permuted content in training.
        Once the context exceeds max_pos, the oldest positions are dropped and RoPE positions shift.

        callback, if given, is called as callback(revealed, queried) before every step and once
        at the end: revealed maps position -> token id, queried lists the window's open positions.
        """
        if input_ids.size(0) != 1:
            raise ValueError("generate_window supports a single prompt")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        window = max(1, min(window, self.max_pos))
        parallel = max(1, parallel)
        self.eval()
        dev = input_ids.device
        revealed = dict(enumerate(input_ids[0].tolist()))
        order = list(revealed)  # positions in the order they were revealed
        end = input_ids.size(1) + max_new_tokens

        while len(revealed) < end:
            first = next(p for p in range(end) if p not in revealed)
            queried = [p for p in range(first, min(first + window, end)) if p not in revealed]
            if callback is not None:
                callback(revealed, queried)
            base = max(0, first + window - self.max_pos)
            content = [p for p in order if p >= base]
            C, Q = len(content), len(queried)

            inputs = torch.tensor([revealed[p] for p in content] + [self.mask_token_id] * Q, device=dev)[None]
            pos = torch.tensor([p - base for p in content + queried], device=dev)[None]
            mask = torch.zeros(C + Q, C + Q, dtype=torch.bool, device=dev)
            mask[:C, :C] = torch.tril(torch.ones(C, C, dtype=torch.bool, device=dev))
            mask[C:, :C] = True
            mask[C:, C:] = torch.eye(Q, dtype=torch.bool, device=dev)

            logits = self._suppress_mask_logit(self(inputs, pos, mask)[0, C:])  # (Q, vocab)
            sampled = sample_logits(logits, temperature, top_k, top_p)  # (Q, 1)
            conf = F.softmax(logits, dim=-1).gather(-1, sampled)[:, 0]
            for i in conf.topk(min(parallel, Q, end - len(revealed))).indices.tolist():
                revealed[queried[i]] = int(sampled[i, 0])
                order.append(queried[i])

        if callback is not None:
            callback(revealed, [])
        return torch.tensor([[revealed[p] for p in range(end)]], device=dev)

    @torch.no_grad()
    def infill(
        self,
        input_ids: torch.Tensor,
        mask: torch.Tensor,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        parallel: int = 4,
    ) -> torch.Tensor:
        """Fill positions where ``mask`` is True, conditioning on every other token.

        Revealed tokens (prefix and suffix) are the content. Each step queries the
        still-hidden positions in one pass: a query sees the revealed tokens and
        itself, never the other queries, as in training. The ``parallel`` most
        confident samples are committed, then the queries are run again.
        """
        if input_ids.ndim != 2 or input_ids.size(0) != 1:
            raise ValueError("infill supports a single sequence of shape (1, L)")
        if mask.shape != input_ids.shape and mask.shape != (input_ids.size(1),):
            raise ValueError(
                f"mask shape {tuple(mask.shape)} must match input_ids {tuple(input_ids.shape)}"
            )
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        length = input_ids.size(1)
        if length > self.max_pos:
            raise ValueError(f"sequence length {length} exceeds max_pos {self.max_pos}")
        hidden_mask = mask.view(-1).bool()
        if not hidden_mask.any():
            return input_ids

        parallel = max(1, parallel)
        self.eval()
        dev = input_ids.device
        ids = input_ids[0].tolist()
        hidden = [i for i, flag in enumerate(hidden_mask.tolist()) if flag]
        revealed = {i: ids[i] for i in range(length) if i not in set(hidden)}
        # Pinned context is already known, left to right. Newly filled tokens append.
        order = [i for i in range(length) if i in revealed]

        while hidden:
            content = list(order)
            room = self.max_pos - len(content)
            if room < 1:
                content = content[-(self.max_pos - 1) :]
                room = 1
            queried = hidden[:room]
            C, Q = len(content), len(queried)

            inputs = torch.tensor(
                [revealed[p] for p in content] + [self.mask_token_id] * Q, device=dev,
            )[None]
            pos = torch.tensor(content + queried, device=dev)[None]
            attn = torch.zeros(C + Q, C + Q, dtype=torch.bool, device=dev)
            if C:
                attn[:C, :C] = torch.tril(torch.ones(C, C, dtype=torch.bool, device=dev))
                attn[C:, :C] = True
            attn[C:, C:] = torch.eye(Q, dtype=torch.bool, device=dev)

            logits = self._suppress_mask_logit(self(inputs, pos, attn)[0, C:])
            sampled = sample_logits(logits, temperature, top_k, top_p)
            conf = F.softmax(logits, dim=-1).gather(-1, sampled)[:, 0]
            keep = conf.topk(min(parallel, Q)).indices.tolist()
            for i in keep:
                pos_i = queried[i]
                revealed[pos_i] = int(sampled[i, 0])
                order.append(pos_i)
                hidden.remove(pos_i)

        return torch.tensor([[revealed[p] for p in range(length)]], device=dev)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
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
            return self._generate_cached(
                input_ids, max_new_tokens, temperature, top_k, top_p, eos_token_id, callback,
            )
        finally:
            self.encoder.release_cache()

    def _generate_cached(
        self, input_ids, max_new_tokens, temperature, top_k, top_p=None, eos_token_id=None, callback=None,
    ):
        L, B, dev = self.max_pos, input_ids.size(0), input_ids.device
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
                pos = torch.arange(c, t, device=dev).expand(B, n)
                self.encoder(self.emb(window[:, c:]), attn_mask=mask, use_cache=True,
                             qk_encoder=self.pos_emb.encode_qk, pos=pos)

            # query at position t: sees the cached content and itself
            q = torch.full((B, 1), self.mask_token_id, dtype=torch.long, device=dev)
            pos = torch.full((B, 1), t, dtype=torch.long, device=dev)
            past = [layer.self_attn.cache.view() for layer in self.encoder.layers]
            x = self.encoder(self.emb(q), use_cache=False, past_kv=past,
                            qk_encoder=self.pos_emb.encode_qk, pos=pos)
            logits = self._suppress_mask_logit(self.head(self.norm(x))[:, 0])
            next_id = sample_logits(logits, temperature, top_k, top_p)
            input_ids = torch.cat((input_ids, next_id), dim=1)
            if callback is not None:
                callback(input_ids)
            if eos_token_id is not None and (next_id == eos_token_id).all():
                break
        return input_ids
