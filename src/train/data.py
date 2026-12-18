"""Training batches: token-bin windows, mapped documents, or a packed stream."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

from core.data import (
    PackedWindowStream,
    WindowDataset,
    context_column_names,
    load_hf_dataset,
    prepend_context,
)
from core.tokenizer import tokenize_with_eos
from train.trainer import PadCollate

log = logging.getLogger(__name__)


class Loaders:
    """The three training sources. Batch size, workers, and splits come from the CLI."""

    def __init__(self, args: argparse.Namespace):
        self.args = args

    def window(self, data: Path) -> tuple[DataLoader, DataLoader]:
        """Fixed-length windows from train.bin / val.bin. Epoch size is --steps-per-epoch."""
        a = self.args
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

    def documents(self, tok) -> tuple[DataLoader, DataLoader, int]:
        """Mapped documents with EOS; returns (train, val, steps_per_epoch).

        Called only when --stream-dataset is not set. --dataset is a Hub id, read
        from dataset/<name> when that save exists and written there otherwise.
        """
        a = self.args
        dataset = load_hf_dataset(a.dataset)
        names = dataset["train"].column_names or []
        context = context_column_names(names)
        keep = ["text", *context]
        remove = [c for c in dataset["train"].column_names if c not in keep]
        if remove:
            dataset = dataset.remove_columns(remove)
        if context:
            log.info("prepending context columns: %s", ", ".join(context))

        def tokenize(batch):
            return tokenize_with_eos(tok, prepend_context(batch), a.seq_len)

        tokenized = dataset.map(tokenize, batched=True, remove_columns=keep)
        tokenized.set_format(type="torch", columns=["input_ids", "attention_mask"])

        collate = PadCollate(
            tok,
            pad_to_multiple_of=a.block_size,
            max_length=a.seq_len if a.model == "set" else None,
        )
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

    def stream(self, tok) -> tuple[DataLoader, DataLoader]:
        """Stream Hub documents packed into exact ``seq_len`` windows.

        Documents are tokenized without truncation, EOS-terminated, and concatenated.
        Epoch size comes from --steps-per-epoch / --val-batches. Title and part are
        prepended to the text when those columns exist. No padding collate: every
        batch is ``[batch_size, seq_len]`` real tokens.
        """
        a = self.args
        if a.workers != 0:
            log.warning("streaming forces --workers 0 (got %d)", a.workers)
            a.workers = 0

        log.info("packing streamed documents into windows of %d", a.seq_len)
        eos = tok.eos_token_id

        def tokenize(batch):
            # No truncation: a long document spans consecutive windows. verbose=False
            # skips the model_max_length warning that truncation used to avoid.
            out = tok(
                prepend_context(batch)["text"],
                add_special_tokens=False,
                truncation=False,
                padding=False,
                return_attention_mask=False,
                verbose=False,
            )
            return {"input_ids": [ids + [eos] for ids in out["input_ids"]]}

        def prepare(ds):
            context = context_column_names(ds.column_names)
            keep = ["text", *context]
            if context:
                log.info("prepending context columns: %s", ", ".join(context))
            return ds.select_columns(keep), keep

        def make_train_stream():
            ds, keep = prepare(load_dataset(a.dataset, split="train", streaming=True))
            ds = ds.shuffle(seed=a.seed, buffer_size=a.shuffle_buffer)
            return ds.map(tokenize, batched=True, remove_columns=keep)

        def make_val_stream():
            ds, keep = prepare(load_dataset(a.dataset, split=a.val_split, streaming=True))
            return ds.map(tokenize, batched=True, remove_columns=keep)

        train = DataLoader(
            PackedWindowStream(
                make_train_stream,
                a.steps_per_epoch * a.batch_size,
                a.seq_len,
                persist=True,
                restart=True,
            ),
            batch_size=a.batch_size,
            pin_memory=True,
            num_workers=0,
        )
        val = DataLoader(
            PackedWindowStream(
                make_val_stream,
                a.val_batches * a.batch_size,
                a.seq_len,
                persist=False,
                restart=False,
            ),
            batch_size=a.batch_size,
            pin_memory=True,
            num_workers=0,
        )
        return train, val
