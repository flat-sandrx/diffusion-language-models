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
        S: float = 8,
        nov: float | None = None,
    ):
        super().__init__()
        if not 0 <= pad_token_id < vocab_size:
            raise ValueError(f"pad_token_id must be in [0, vocab_size), got {pad_token_id}")
        if not 0 <= mask_token_id < vocab_size:
            raise ValueError(f"mask_token_id must be in [0, vocab_size), got {mask_token_id}")
        if pad_token_id == mask_token_id:
            raise ValueError("pad_token_id and mask_token_id must differ")
        if S < 1:
            raise ValueError(f"S must be >= 1, got {S}")

        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.mask_token_id = mask_token_id
        self.max_pos = max_pos
        self.weight_tying = weight_tying
        # trained decoding defaults: keep S tokens per step, look ahead nov positions
        self.S = float(S)
        self.nov = float(2 * S if nov is None else nov)
        if self.nov < 1:
            raise ValueError(f"nov must be >= 1, got {self.nov}")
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

    def decode_window(self, window: int | None, parallel: int | None) -> tuple[int, int]:
        """Resolve generate() window and parallel; None means the trained nov and S."""
        if window is None:
            window = int(self.nov)
        if parallel is None:
            parallel = int(self.S)
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if parallel < 1:
            raise ValueError(f"parallel must be >= 1, got {parallel}")
        return min(window, self.max_pos), parallel

    @staticmethod
    def _first_open(revealed: dict[int, int], end: int) -> int | None:
        for p in range(end):
            if p not in revealed:
                return p
        return None

    @staticmethod
    def _eos_cut(revealed: dict[int, int], prompt_len: int, eos_token_id: int | None) -> int | None:
        """First EOS at or after the prompt, once every earlier position is filled."""
        if eos_token_id is None:
            return None
        p = prompt_len
        while p in revealed:
            if revealed[p] == eos_token_id:
                return p
            p += 1
        return None

    def _window_finished(
        self,
        revealed: dict[int, int],
        prompt_len: int,
        end: int,
        eos_token_id: int | None,
    ) -> bool:
        if len(revealed) >= end:
            return True
        return self._eos_cut(revealed, prompt_len, eos_token_id) is not None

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
        """Fill positions where mask is True, conditioning on every other token.

        Revealed tokens (prefix and suffix) are the content. Each step queries the
        still-hidden positions in one pass: a query sees the revealed tokens and
        itself, never the other queries, as in training. The parallel most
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
        window: int | None = None,
        parallel: int | None = None,
    ) -> torch.Tensor:
        """Extend (B, t) prompts by sliding-window sampling.

        Each step queries the open positions in the next window slots and
        keeps the parallel most confident samples. Defaults are the trained
        nov and S. window=1 is next-token generation.

        Stops at max_new_tokens or EOS. callback(revealed, queried) is for a
        single prompt.
        """
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, seq)")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if callback is not None and input_ids.size(0) != 1:
            raise ValueError("generate callback supports a single prompt")
        window, parallel = self.decode_window(window, parallel)
        self.eval()
        if max_new_tokens == 0:
            return input_ids

        B, dev = input_ids.size(0), input_ids.device
        prompt_lens = [input_ids.size(1)] * B
        revealed = [dict(enumerate(row)) for row in input_ids.tolist()]
        order = [list(range(n)) for n in prompt_lens]
        ends = [n + max_new_tokens for n in prompt_lens]

        while True:
            active = [
                b for b in range(B)
                if not self._window_finished(revealed[b], prompt_lens[b], ends[b], eos_token_id)
            ]
            if not active:
                break

            packed = []
            for b in active:
                first = self._first_open(revealed[b], ends[b])
                queried = [p for p in range(first, min(first + window, ends[b])) if p not in revealed[b]]
                if callback is not None:
                    callback(revealed[b], queried)
                base = max(0, first + window - self.max_pos)
                content = [p for p in order[b] if p >= base]
                packed.append((b, content, queried, base, first))

            Cmax = max(len(content) for _, content, _, _, _ in packed)
            Qmax = max(len(queried) for _, _, queried, _, _ in packed)
            T = Cmax + Qmax
            n = len(packed)
            inputs = torch.full((n, T), self.pad_token_id, dtype=torch.long, device=dev)
            pos = torch.zeros(n, T, dtype=torch.long, device=dev)
            mask = torch.zeros(n, 1, T, T, dtype=torch.bool, device=dev)

            for i, (b, content, queried, base, _) in enumerate(packed):
                C, Q = len(content), len(queried)
                if C:
                    inputs[i, :C] = torch.tensor([revealed[b][p] for p in content], device=dev)
                    pos[i, :C] = torch.tensor([p - base for p in content], device=dev)
                    mask[i, 0, :C, :C] = torch.tril(torch.ones(C, C, dtype=torch.bool, device=dev))
                inputs[i, Cmax:Cmax + Q] = self.mask_token_id
                pos[i, Cmax:Cmax + Q] = torch.tensor([p - base for p in queried], device=dev)
                if C:
                    mask[i, 0, Cmax:Cmax + Q, :C] = True
                mask[i, 0, Cmax:Cmax + Q, Cmax:Cmax + Q] = torch.eye(Q, dtype=torch.bool, device=dev)
                # padded slots keep a self-loop so attention never sees an empty key set
                for pad_at in list(range(C, Cmax)) + list(range(Cmax + Q, T)):
                    mask[i, 0, pad_at, pad_at] = True

            logits = self._suppress_mask_logit(self(inputs, pos, mask)[:, Cmax:])  # (n, Qmax, vocab)
            for i, (b, _, queried, _, _) in enumerate(packed):
                Q = len(queried)
                row_logits = logits[i, :Q]
                sampled = sample_logits(row_logits, temperature, top_k, top_p)
                conf = F.softmax(row_logits, dim=-1).gather(-1, sampled)[:, 0]
                remaining = ends[b] - len(revealed[b])
                for j in conf.topk(min(parallel, Q, remaining)).indices.tolist():
                    revealed[b][queried[j]] = int(sampled[j, 0])
                    order[b].append(queried[j])

        if callback is not None:
            callback(revealed[0], [])

        rows = []
        for b in range(B):
            cut = self._eos_cut(revealed[b], prompt_lens[b], eos_token_id)
            last = cut if cut is not None else ends[b] - 1
            rows.append([revealed[b][p] for p in range(last + 1)])
        width = max(len(row) for row in rows)
        out = torch.full((B, width), self.pad_token_id, dtype=torch.long, device=dev)
        for b, row in enumerate(rows):
            out[b, :len(row)] = torch.tensor(row, dtype=torch.long, device=dev)
        return out
