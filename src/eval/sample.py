"""Sample continuations and infills from one loaded checkpoint."""

from __future__ import annotations

import logging
import time
from collections import defaultdict

import torch

from eval.data import Documents

log = logging.getLogger(__name__)


class Sampler:
    """Continuation and infill sampling for one loaded model."""

    def __init__(
        self,
        model,
        name: str,
        tok,
        device: torch.device,
        *,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
        num_steps: int,
        block_size: int | None = None,
        window: int | None = None,
        parallel: int | None = None,
    ):
        self.model = model
        self.name = name
        self.tok = tok
        self.device = device
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.num_steps = num_steps
        self.block_size = block_size
        self.window = window
        self.parallel = parallel

    def generate(self, texts: list[str], *, tokens: int, prompt_tokens: int, batch_size: int) -> list[dict]:
        """Prefix continuation. Records the human continuation of the same length budget."""
        items: list[tuple[list[int], list[int]]] = []
        for text in texts:
            ids = self.encode(text)
            cut = Documents.prompt_cut(ids, self.decode, text, prompt_tokens)
            if cut is None:
                continue
            reference = ids[cut : cut + tokens]
            if not reference:
                continue
            items.append((ids[:cut], reference))
        if not items:
            raise ValueError("no document was long enough to prompt")

        groups: dict[int, list[tuple[list[int], list[int]]]] = defaultdict(list)
        for item in items:
            groups[len(item[0])].append(item)

        pad_id = getattr(self.model, "pad_token_id", None)
        eos_id = self.tok.eos_token_id
        records = []
        for group in groups.values():
            for start in range(0, len(group), batch_size):
                batch = group[start : start + batch_size]
                prompts = torch.tensor([row[0] for row in batch], device=self.device)
                out, elapsed = self.timed(lambda: self.generate_batch(prompts, tokens, eos_id))
                for row, (prompt_ids, reference_ids) in zip(out, batch):
                    pred_ids = self.continuation(row, len(prompt_ids), pad_id, eos_id, tokens)
                    records.append({
                        "task": "generate",
                        "model": self.name,
                        "prompt": self.decode(prompt_ids),
                        "prediction": self.decode(pred_ids),
                        "reference": self.decode(reference_ids),
                        "prediction_ids": pred_ids,
                        "seconds": elapsed,
                    })
        log.info("%s generate: %d samples", self.name, len(records))
        return records

    def infill(self, texts: list[str], *, seq_len: int, span_frac: float) -> list[dict]:
        """Fill one middle span. AR continues from the prefix and does not see the suffix."""
        block_size = self.model.block_size if self.name == "block" else None
        records = []
        for text in texts:
            ids = self.encode(text)
            usable = min(len(ids), seq_len)
            if block_size is not None:
                usable = (usable // block_size) * block_size
            ids = ids[:usable]
            span = Documents.infill_span(len(ids), span_frac, block_size)
            if span is None:
                continue
            start, end, restricted = span
            prefix, gold, suffix = ids[:start], ids[start:end], ids[end:]
            pred, elapsed = self.timed(lambda: self.fill(prefix, gold, suffix))
            records.append({
                "task": "infill",
                "model": self.name,
                "prefix": self.decode(prefix),
                "prediction": self.decode(pred),
                "reference": self.decode(gold),
                "suffix": self.decode(suffix),
                "document": self.decode(prefix + pred + suffix),
                "restricted": restricted,
                "prediction_ids": pred,
                "seconds": elapsed,
            })
        if not records:
            raise ValueError("no document was long enough to infill")
        log.info(
            "%s infill: %d samples (%d clipped to one block)",
            self.name, len(records), sum(r["restricted"] for r in records),
        )
        return records

    def timed(self, call):
        """Wall time of one model call, after the device has finished the work."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        result = call()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return result, time.perf_counter() - started

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def continuation(
        self,
        row: torch.Tensor,
        prompt_len: int,
        pad_id: int | None,
        eos_id: int | None,
        limit: int,
    ) -> list[int]:
        kept: list[int] = []
        for token in row[prompt_len:].tolist():
            if pad_id is not None and token == pad_id:
                continue
            if eos_id is not None and token == eos_id:
                break
            kept.append(token)
            if len(kept) >= limit:
                break
        return kept

    def generate_batch(self, prompts: torch.Tensor, tokens: int, eos_id: int | None):
        kwargs = dict(
            max_new_tokens=tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            eos_token_id=eos_id,
        )
        if self.name == "block":
            return self.model.generate(
                prompts, num_steps=self.num_steps, block_size=self.block_size, **kwargs,
            )
        if self.name == "set":
            return self.model.generate(
                prompts, window=self.window, parallel=self.parallel, **kwargs,
            )
        return self.model.generate(prompts, **kwargs)

    def fill(self, prefix: list[int], gold: list[int], suffix: list[int]) -> list[int]:
        span = len(gold)
        if self.name == "ar":
            prompt = torch.tensor([prefix], device=self.device)
            out = self.model.generate(
                prompt,
                max_new_tokens=span,
                temperature=self.temperature,
                top_k=self.top_k,
                top_p=self.top_p,
                eos_token_id=None,
            )
            return out[0, len(prefix) : len(prefix) + span].tolist()

        full = prefix + gold + suffix
        hidden = torch.zeros(1, len(full), dtype=torch.bool, device=self.device)
        hidden[:, len(prefix) : len(prefix) + span] = True
        ids = torch.tensor([full], device=self.device)
        kwargs = dict(temperature=self.temperature, top_k=self.top_k, top_p=self.top_p)
        if self.name == "block":
            out = self.model.infill(ids, hidden, num_steps=self.num_steps, **kwargs)
        else:
            out = self.model.infill(ids, hidden, **kwargs)
        return out[0, len(prefix) : len(prefix) + span].tolist()
