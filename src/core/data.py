"""Datasets shared by training and evaluation.

Hugging Face saves live under ``dataset/<name>``. Token bins are uint16 windows.
Context columns are prepended the same way for training and held-out text.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset, load_from_disk
from torch.utils.data import Dataset, IterableDataset

from core.tokenizer import load_hf_tokenizer

log = logging.getLogger(__name__)

CONTEXT_COLUMNS = (("title", "#"), ("part", "##"))


def load_hf_dataset(dataset_id: str):
    """Load ``dataset/<name>`` when that save exists; otherwise download and save it there."""
    name = dataset_id.rstrip("/").rsplit("/", 1)[-1]
    if not name or name in (".", ".."):
        raise ValueError(f"not a Hugging Face dataset id: {dataset_id}")
    path = Path("dataset") / name
    if (path / "dataset_dict.json").is_file() or (path / "dataset_info.json").is_file():
        logging.info("loading dataset from %s", path)
        return load_from_disk(str(path))
    logging.info("downloading %s to %s", dataset_id, path)
    dataset = load_dataset(dataset_id)
    path.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(path))
    logging.info("saved dataset to %s", path)
    return dataset


def context_column_names(columns) -> list[str]:
    """Context columns from ``CONTEXT_COLUMNS`` that this dataset actually has."""
    present = set(columns or [])
    return [name for name, _ in CONTEXT_COLUMNS if name in present]


def prepend_context(batch: dict[str, Any]) -> dict[str, list[str]]:
    """Put context values above the text as markdown headings.

    ``title`` is a ``#`` line and ``part`` is a ``##`` line. Empty values are
    skipped, and each value is collapsed to one line. A blank line separates
    the heading block from the body, so the boundary stays put when a column
    is missing. No column names are written.
    """
    texts = []
    for i, text in enumerate(batch["text"]):
        lines = []
        for col, marker in CONTEXT_COLUMNS:
            if col not in batch:
                continue
            value = batch[col][i]
            if not value:
                continue
            line = " ".join(str(value).split())
            if line:
                lines.append(f"{marker} {line}")
        texts.append("\n".join(lines) + "\n\n" + text if lines else text)
    return {"text": texts}


def load_stream_meta(data: Path) -> dict:
    """Load ``meta.json`` written next to a token stream."""
    meta_path = Path(data) / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"token stream {data} is missing meta.json")
    return json.loads(meta_path.read_text())


def load_stream_tokenizer(
    data: Path,
    tokenizer: str,
    meta: dict | None = None,
):
    """Tokenizer that wrote the token stream. Returns ``(tokenizer, resolved name)``.

    Ids in the bins are that tokenizer's ids. ``tokenizer`` is the name the
    caller asked for; ``meta.json`` wins when it records a different one.
    Pass ``meta`` when the caller already loaded it.
    """
    if meta is None:
        meta = load_stream_meta(data)
    name = meta.get("tokenizer", tokenizer)
    if name != tokenizer:
        log.info("using tokenizer %s from %s/meta.json", name, data)
    tok = load_hf_tokenizer(name)
    vocab = meta.get("vocab_size")
    if vocab is not None and vocab != len(tok):
        raise ValueError(f"meta vocab_size {vocab} does not match tokenizer {name} ({len(tok)})")
    return tok, name


class WindowDataset(Dataset):
    """Length-L windows of a flat uint16 token stream.

    Random starts when `fixed` is False, otherwise evenly spaced. The memmap is
    opened on first read so DataLoader workers can pickle the dataset.
    """

    def __init__(self, path: Path, L: int, n_samples: int, fixed: bool):
        self.path = str(path)
        self.L = L
        self.n = n_samples
        self.fixed = fixed
        n_tokens = path.stat().st_size // np.dtype(np.uint16).itemsize
        if n_tokens < L:
            raise ValueError(f"{path} has {n_tokens} tokens, shorter than window {L}")
        self.n_tokens = n_tokens
        self.stride = max(1, (n_tokens - L) // max(n_samples, 1))
        self._data: np.memmap | None = None

    def __len__(self) -> int:
        return self.n

    def _memmap(self) -> np.memmap:
        if self._data is None:
            self._data = np.memmap(self.path, dtype=np.uint16, mode="r")
        return self._data

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        data = self._memmap()
        if self.fixed:
            s = i * self.stride
        else:
            s = int(torch.randint(0, self.n_tokens - self.L + 1, (1,)))
        window = np.asarray(data[s:s + self.L], dtype=np.int64)
        return {"input_ids": torch.from_numpy(window)}


class PackedWindowStream(IterableDataset):
    """Yield `n` exact-length windows from EOS-terminated documents.

    Documents are concatenated into a token buffer. A window is emitted once the
    buffer holds `seq_len` tokens; the leftover stays in the buffer. A window may
    start mid-document. EOS is the only document boundary.

    The buffer and document cursor persist across epochs when `persist` is set,
    so training does not drop a partial window or reread the start of the stream.
    `restart` opens a new stream when the current one is exhausted. Validation
    leaves both off: each epoch rereads the same prefix and stops at the end of
    the split instead of cycling it.
    """

    def __init__(
        self,
        make_stream: Callable[[], Any],
        n: int,
        seq_len: int,
        *,
        persist: bool,
        restart: bool,
    ):
        super().__init__()
        self.make_stream = make_stream
        self.n = n
        self.seq_len = seq_len
        self.persist = persist
        self.restart = restart
        self._it: Iterator[Any] | None = None
        self._buf: list[int] = []

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        if torch.utils.data.get_worker_info() is not None:
            raise RuntimeError("PackedWindowStream requires --workers 0")
        if not self.persist or self._it is None:
            self._it = iter(self.make_stream())
            self._buf = []
        produced = 0
        while produced < self.n:
            while len(self._buf) < self.seq_len:
                example = self._next_document()
                if example is None:
                    return
                ids = example["input_ids"]
                self._buf.extend(ids.tolist() if torch.is_tensor(ids) else ids)
            window = self._buf[:self.seq_len]
            del self._buf[:self.seq_len]
            yield {"input_ids": torch.tensor(window, dtype=torch.long)}
            produced += 1

    def _next_document(self) -> Mapping[str, Any] | None:
        assert self._it is not None
        try:
            return next(self._it)
        except StopIteration:
            if not self.restart:
                return None
            self._it = iter(self.make_stream())
            return next(self._it)
