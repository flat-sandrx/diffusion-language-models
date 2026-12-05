"""Tokenize TinyStories once with the GPT-2 tokenizer into flat uint16 token streams.

Stories are concatenated, each followed by an EOS token. All models then train on random
fixed-length windows of the same stream (see train.py), so they see identical data.

    python src/prepare_data.py --out data/tinystories
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

from core.tokenizer import ensure_special_tokens


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/tinystories")
    ap.add_argument("--tokenizer", default="gpt2")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args()

    tok = ensure_special_tokens(AutoTokenizer.from_pretrained(a.tokenizer))
    eos = tok.eos_token_id
    vocab = len(tok)
    assert vocab < 2**16, "uint16 storage needs vocab < 65536"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("roneneldan/TinyStories")

    def encode(batch):
        ids = tok(batch["text"], add_special_tokens=False)["input_ids"]
        ids = [x + [eos] for x in ids]
        return {"ids": ids, "n": [len(x) for x in ids]}

    meta = {
        "tokenizer": a.tokenizer,
        "vocab_size": vocab,
        "eos_id": eos,
        "pad_token_id": tok.pad_token_id,
        "mask_token_id": tok.mask_token_id,
    }
    for split, name in (("train", "train"), ("validation", "val")):
        enc = ds[split].map(encode, batched=True, num_proc=a.workers, remove_columns=ds[split].column_names)
        total = int(sum(enc["n"]))
        arr = np.memmap(out / f"{name}.bin", dtype=np.uint16, mode="w+", shape=(total,))
        pos = 0
        for i in range(0, len(enc), 50_000):
            flat = np.fromiter((t for row in enc[i:i + 50_000]["ids"] for t in row), dtype=np.uint16)
            arr[pos:pos + len(flat)] = flat
            pos += len(flat)
        arr.flush()
        assert pos == total
        meta[f"{name}_tokens"] = total
        print(f"{name}: {len(enc)} stories, {total} tokens")

    (out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
