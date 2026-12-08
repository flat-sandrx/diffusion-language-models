"""Held-out documents and the prompt or span cut from each one."""

from __future__ import annotations

import logging

from core.data import context_column_names, load_hf_dataset, prepend_context

log = logging.getLogger(__name__)


class Documents:
    """First documents of a split, and the prompt or span cut from a token sequence."""

    def __init__(self, dataset_id: str, split: str, n: int):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.dataset_id = dataset_id
        self.split = split
        self.n = n

    def load(self) -> list[str]:
        """Non-empty documents, with the training context prefix.

        The dataset is the cache from :func:`core.data.load_hf_dataset`. ``title``
        and ``part`` are prepended the same way as training when those columns exist.
        """
        dataset = load_hf_dataset(self.dataset_id)
        if self.split not in dataset:
            names = ", ".join(dataset.keys())
            raise ValueError(f"split {self.split!r} not in {self.dataset_id} (have {names})")
        data = dataset[self.split]
        names = data.column_names or []
        if "text" not in names:
            raise ValueError(f"{self.dataset_id} [{self.split}] has no text column")
        keep = ["text", *context_column_names(names)]
        texts: list[str] = []
        step = max(self.n, 256)
        for start in range(0, len(data), step):
            batch = data[start : start + step]
            prepared = prepend_context({col: batch[col] for col in keep})["text"]
            for text in prepared:
                if text and str(text).strip():
                    texts.append(str(text))
                if len(texts) >= self.n:
                    log.info("loaded %d documents from %s [%s]", len(texts), self.dataset_id, self.split)
                    return texts
        if not texts:
            raise ValueError(f"{self.dataset_id} [{self.split}] has no usable documents")
        log.info(
            "loaded %d documents from %s [%s] (fewer than %d)",
            len(texts), self.dataset_id, self.split, self.n,
        )
        return texts

    @staticmethod
    def prompt_cut(ids: list[int], decode, text: str, prompt_tokens: int) -> int | None:
        """Number of leading tokens to use as the prompt.

        The cut is the first ``.?!`` that occurs before the midpoint of ``text``.
        When that boundary is missing, the cut is the first ``prompt_tokens`` tokens.
        Returns None when the document cannot yield a prompt and a continuation.
        """
        if prompt_tokens < 1:
            raise ValueError("prompt_tokens must be >= 1")
        if len(ids) < 2:
            return None
        mid = len(text) // 2
        boundary = None
        for index, char in enumerate(text):
            if index >= mid:
                break
            if char in ".?!":
                boundary = index + 1
                break
        if boundary is None:
            if len(ids) <= prompt_tokens:
                return None
            return prompt_tokens
        if len(decode(ids)) < boundary:
            return None
        lo, hi = 1, len(ids)
        while lo < hi:
            mid_tok = (lo + hi) // 2
            if len(decode(ids[:mid_tok])) >= boundary:
                hi = mid_tok
            else:
                lo = mid_tok + 1
        if lo >= len(ids):
            return None
        return lo

    @staticmethod
    def infill_span(
        length: int,
        span_frac: float,
        block_size: int | None,
    ) -> tuple[int, int, bool] | None:
        """``(start, end, restricted)`` of a middle span, or None if it cannot be cut.

        ``restricted`` is True when a block model had to clip the span into the
        single block that contains its midpoint. The span keeps a non-empty prefix
        and a non-empty suffix.
        """
        if not 0.0 < span_frac < 1.0:
            raise ValueError(f"span_frac must be in (0, 1), got {span_frac}")
        if length < 3:
            return None
        span = min(max(1, int(round(length * span_frac))), length - 2)
        start = (length - span) // 2
        end = start + span
        restricted = False
        if block_size is not None:
            if block_size < 1 or length % block_size != 0:
                return None
            mid = (start + end - 1) // 2
            block_start = (mid // block_size) * block_size
            block_end = block_start + block_size
            if start < block_start or end > block_end:
                restricted = True
                start, end = block_start, block_end
            if start < 1 or end > length - 1:
                n_blocks = length // block_size
                if n_blocks < 3:
                    return None
                start = (n_blocks // 2) * block_size
                end = start + block_size
                restricted = True
        if start < 1 or end > length - 1 or start >= end:
            return None
        return start, end, restricted
