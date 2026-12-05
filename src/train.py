"""Train the AR, block diffusion or set diffusion LM under identical conditions.

A flat token stream (prepare_data.py), mapped HF documents, or a streamed HF dataset.
Same tokenizer, batch size, optimizer, LR schedule, width/depth and seed for all three;
only the model class and its objective differ.

    python src/train.py --model ar|block|set --data data/tinystories --out checkpoints/ar
    python src/train.py --model ar|block|set --data data/TinyStories --out checkpoints/ar
    python src/train.py --model ar --stream-dataset --dataset BUT-FIT/BUT-LCC \\
        --val-split test --workers 0 --out checkpoints/cz-ar
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset, load_from_disk
from torch.utils.data import DataLoader, Dataset, IterableDataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from core.autoregressive import ARTransformer
from core.blockdiffusion import BlockDiffusionTransformer
from core.tokenizer import ensure_special_tokens, tokenize_with_eos
from core.training import ModelSaver, PadCollate, Trainer
from set_diffusion.set_diffusion import get_wk
from set_diffusion.set_dlm import SetDLM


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


class PersistentStream(IterableDataset):
    """Yield `n` examples per epoch from a HF stream that continues across epochs."""

    def __init__(self, make_stream: Callable[[], Any], n: int):
        super().__init__()
        self.make_stream = make_stream
        self.n = n
        self._it: Iterator[Any] | None = None

    def __iter__(self):
        if torch.utils.data.get_worker_info() is not None:
            raise RuntimeError("PersistentStream requires --workers 0 (streaming)")
        if self._it is None:
            self._it = iter(self.make_stream())
        for _ in range(self.n):
            try:
                yield next(self._it)
            except StopIteration:
                self._it = iter(self.make_stream())
                yield next(self._it)


def load_tokenizer(name: str = "gpt2"):
    """HF tokenizer with pad/mask guaranteed in-vocab (see ensure_special_tokens)."""
    return ensure_special_tokens(AutoTokenizer.from_pretrained(name))


def is_token_stream(path: Path) -> bool:
    return (path / "train.bin").is_file() and (path / "val.bin").is_file()


def load_stream_tokenizer(a: argparse.Namespace, data: Path):
    """Tokenizer that wrote the token stream; ids in the bins are its ids."""
    meta_path = data / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"token stream {data} is missing meta.json")
    meta = json.loads(meta_path.read_text())
    name = meta.get("tokenizer", a.tokenizer)
    if name != a.tokenizer:
        logging.info("using tokenizer %s from %s", name, meta_path)
    a.tokenizer = name
    tok = load_tokenizer(name)
    vocab = meta.get("vocab_size")
    if vocab is not None and vocab != len(tok):
        raise ValueError(f"meta vocab_size {vocab} does not match tokenizer {name} ({len(tok)})")
    return tok


def build_model(a: argparse.Namespace, tokenizer):
    """Build AR / block / set with vocab_size = len(tokenizer) after ensure_special_tokens."""
    vocab = len(tokenizer)
    pad_id, mask_id = tokenizer.pad_token_id, tokenizer.mask_token_id
    ff = 4 * a.d_model
    if a.model == "ar":
        model = ARTransformer(vocab, d_model=a.d_model, nhead=a.heads, num_layers=a.layers,
                              dim_feedforward=ff, max_seq_len=a.seq_len, dropout=a.dropout,
                              norm_first=True, pad_token_id=pad_id, weight_tying=a.weight_tying)
        return model, {}
    if a.model == "block":
        model = BlockDiffusionTransformer(a.block_size, vocab, d_model=a.d_model, nhead=a.heads,
                                          num_layers=a.layers, dim_feedforward=ff, max_seq_len=a.seq_len,
                                          dropout=a.dropout, norm_first=True, pad_token_id=pad_id,
                                          mask_token_id=mask_id, weight_tying=a.weight_tying)
        return model, {}
    w, k = get_wk(a.seq_len, a.S, a.nov if a.nov is not None else 2 * a.S)
    model = SetDLM(vocab, pad_token_id=pad_id, mask_token_id=mask_id,
                   d=a.d_model, h=a.heads, n_layers=a.layers, max_pos=a.seq_len, dropout=a.dropout,
                   norm_first=True, weight_tying=a.weight_tying)
    return model, {"w": w, "k": k, "mask_id": mask_id}


def make_collate(a: argparse.Namespace, tok) -> PadCollate:
    return PadCollate(
        tok,
        pad_to_multiple_of=a.block_size,
        max_length=a.seq_len if a.model == "set" else None,
    )


def build_window_loaders(a: argparse.Namespace, data: Path) -> tuple[DataLoader, DataLoader]:
    """Fixed-length windows from train.bin / val.bin. Epoch size is --steps-per-epoch."""
    train = DataLoader(
        WindowDataset(data / "train.bin", a.seq_len, a.steps_per_epoch * a.batch_size, False),
        batch_size=a.batch_size,
        num_workers=a.workers,
        drop_last=True,
        pin_memory=True,
        persistent_workers=a.workers > 0,
    )
    val = DataLoader(
        WindowDataset(data / "val.bin", a.seq_len, a.val_batches * a.batch_size, True),
        batch_size=a.batch_size,
        num_workers=a.workers,
        pin_memory=True,
    )
    return train, val


# Heading marker per context column, in document order. Symbols rather than
# English names, so the same skeleton works in any language. A missing column
# is omitted; the marker still says which role the line has.
CONTEXT_COLUMNS = (("title", "#"), ("part", "##"))


def load_local_dataset(path: Path):
    """A directory already on disk: save_to_disk layout, or a folder load_dataset can read."""
    if (path / "dataset_dict.json").is_file() or (path / "dataset_info.json").is_file():
        logging.info("loading dataset from %s", path)
        return load_from_disk(str(path))
    logging.info("loading dataset from %s", path)
    return load_dataset(str(path))


def text_columns(column_names: list[str] | None) -> list[str]:
    """`text`, plus `title` and `part` when the dataset has them."""
    names = column_names or []
    return ["text", *[name for name, _ in CONTEXT_COLUMNS if name in names]]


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


def build_document_loaders(a: argparse.Namespace, tok) -> tuple[DataLoader, DataLoader, int]:
    """Mapped documents with EOS; returns (train, val, steps_per_epoch).

    Called only when --stream-dataset is not set. --dataset is loaded from disk
    when that path exists; otherwise it is a Hub id, cached under --data.
    """
    local = Path(a.dataset)
    if local.exists():
        dataset = load_local_dataset(local)
    else:
        data = Path(a.data)
        if (data / "dataset_dict.json").exists():
            dataset = load_from_disk(str(data))
        else:
            dataset = load_dataset(a.dataset)
            data.mkdir(parents=True, exist_ok=True)
            dataset.save_to_disk(str(data))
            logging.info("saved dataset to %s", data)

    keep = text_columns(dataset["train"].column_names)
    remove = [c for c in dataset["train"].column_names if c not in keep]
    if remove:
        dataset = dataset.remove_columns(remove)
    context = [c for c in keep if c != "text"]
    if context:
        logging.info("prepending context columns: %s", ", ".join(context))

    def tokenize(batch):
        return tokenize_with_eos(tok, prepend_context(batch), a.seq_len)

    tokenized = dataset.map(
        tokenize,
        batched=True,
        remove_columns=keep,
    )
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask"])

    collate = make_collate(a, tok)
    data_generator = torch.Generator()
    data_generator.manual_seed(a.seed)
    train = DataLoader(
        tokenized["train"],
        batch_size=a.batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=data_generator,
        num_workers=a.workers,
        pin_memory=True,
        persistent_workers=a.workers > 0,
    )
    val = DataLoader(
        tokenized[a.val_split],
        batch_size=a.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=a.workers,
        pin_memory=True,
    )
    return train, val, len(train)


def build_stream_loaders(a: argparse.Namespace, tok) -> tuple[DataLoader, DataLoader]:
    """Stream Hub documents; epoch size from --steps-per-epoch / --val-batches.

    Title and part are prepended to the text when those columns exist.
    """
    if a.workers != 0:
        logging.warning("streaming forces --workers 0 (got %d)", a.workers)
        a.workers = 0

    collate = make_collate(a, tok)

    def tokenize(batch):
        return tokenize_with_eos(tok, prepend_context(batch), a.seq_len)

    def prepare(ds):
        keep = text_columns(ds.column_names)
        context = [c for c in keep if c != "text"]
        if context:
            logging.info("prepending context columns: %s", ", ".join(context))
        return ds.select_columns(keep), keep

    def make_train_stream():
        ds, keep = prepare(load_dataset(a.dataset, split="train", streaming=True))
        ds = ds.shuffle(seed=a.seed, buffer_size=a.shuffle_buffer)
        return ds.map(tokenize, batched=True, remove_columns=keep)

    def make_val_stream():
        ds, keep = prepare(load_dataset(a.dataset, split=a.val_split, streaming=True))
        return ds.map(tokenize, batched=True, remove_columns=keep).take(
            a.val_batches * a.batch_size
        )

    train = DataLoader(
        PersistentStream(make_train_stream, a.steps_per_epoch * a.batch_size),
        batch_size=a.batch_size,
        collate_fn=collate,
        pin_memory=True,
        num_workers=0,
    )
    val = DataLoader(
        make_val_stream(),
        batch_size=a.batch_size,
        collate_fn=collate,
        pin_memory=True,
        num_workers=0,
    )
    return train, val


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["ar", "block", "set"], required=True)
    ap.add_argument("--data", default="data/TinyStories",
                    help="token stream directory (train.bin, val.bin) or HF save_to_disk path; "
                         "ignored with --stream-dataset")
    ap.add_argument("--dataset", default="roneneldan/TinyStories",
                    help="Hugging Face dataset id; a local path is used when it exists "
                         "and --stream-dataset is not set")
    ap.add_argument("--stream-dataset", action="store_true",
                    help="stream from the Hub (text, plus title and part when present; no local cache)")
    ap.add_argument("--val-split", default="validation",
                    help="validation split name")
    ap.add_argument("--tokenizer", default="gpt2")
    ap.add_argument("--out", required=True, help="output directory (model.pt, metrics.json, config.json)")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20, help="validation happens after each epoch")
    ap.add_argument("--steps-per-epoch", type=int, default=1000,
                    help="training batches per epoch for a token stream or --stream-dataset")
    ap.add_argument("--val-batches", type=int, default=100,
                    help="validation batches per epoch for a token stream or --stream-dataset")
    ap.add_argument("--shuffle-buffer", type=int, default=10_000,
                    help="HF IterableDataset shuffle buffer when --stream-dataset")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of steps")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("-d", "--d-model", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--weight-tying", action=argparse.BooleanOptionalAction, default=True,
                    help="share the token embedding and the output projection (default: on)")
    ap.add_argument("--block-size", type=int, default=4, help="block diffusion block size / pad multiple")
    ap.add_argument("-S", type=float, default=8, help="set diffusion: max tokens predicted in parallel")
    ap.add_argument("--nov", type=float, default=None, help="set diffusion: max lookahead (default 2*S)")
    ap.add_argument("--workers", type=int, default=2,
                    help="DataLoader workers (forced to 0 with --stream-dataset)")
    ap.add_argument("--amp", action="store_true", help="bfloat16 autocast (needs Ampere or newer)")
    ap.add_argument("--patience", type=int, default=None, help="early stopping patience in epochs (default: off, fixed budget)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_float32_matmul_precision("high")

    data = Path(a.data)
    token_stream = not a.stream_dataset and is_token_stream(data)
    tok = load_stream_tokenizer(a, data) if token_stream else load_tokenizer(a.tokenizer)
    if a.stream_dataset:
        train, val = build_stream_loaders(a, tok)
        steps_per_epoch = a.steps_per_epoch
    elif token_stream:
        train, val = build_window_loaders(a, data)
        steps_per_epoch = a.steps_per_epoch
    else:
        train, val, steps_per_epoch = build_document_loaders(a, tok)

    vocab = len(tok)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    steps = a.epochs * steps_per_epoch

    model, kwargs = build_model(a, tok)
    n_params = sum(p.numel() for p in model.parameters())
    logging.info("model=%s params=%.2fM device=%s steps=%d train_batches/epoch=%d",
                 a.model, n_params / 1e6, device, steps, steps_per_epoch)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({
        **vars(a), **kwargs,
        "tokenizer": a.tokenizer,
        "vocab_size": vocab,
        "pad_token_id": tok.pad_token_id,
        "mask_token_id": tok.mask_token_id,
        "norm_first": True,
        "params": n_params,
    }, indent=2))

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(a.warmup * steps)), steps)
    trainer = Trainer(opt, sched, device, max_grad_norm=a.grad_clip,
                      autocast_dtype=torch.bfloat16 if a.amp else None, patience=a.patience)
    best = trainer(model, train, val, a.epochs, ModelSaver(str(out / "model.pt")),
                   metrics_path=out / "metrics.json", **kwargs)
    logging.info("best val loss %.4f", best)


if __name__ == "__main__":
    main()
