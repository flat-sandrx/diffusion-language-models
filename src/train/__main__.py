"""Train the AR, block diffusion or set diffusion LM under identical conditions.

A flat token stream (prepare_data.py), mapped HF documents, or a streamed HF dataset
packed into ``--seq-len`` windows.
Same tokenizer, batch size, optimizer, LR schedule, width/depth and seed for all three;
only the model class and its objective differ.

    python -m train --model ar|block|set --data data/tinystories --out checkpoints/ar
    python -m train --model ar|block|set --dataset roneneldan/TinyStories --out checkpoints/ar
    python -m train --model ar --stream-dataset --dataset BUT-FIT/BUT-LCC \\
        --val-split test --workers 0 --out checkpoints/cz-ar
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from transformers import get_cosine_schedule_with_warmup

from core.data import load_stream_meta, load_stream_tokenizer
from core.model_loader import build_model
from core.tokenizer import load_hf_tokenizer
from train.data import Loaders
from train.trainer import ModelSaver, Trainer


log = logging.getLogger(__name__)


class Train:
    """CLI for one training run."""

    def __init__(self, args: argparse.Namespace):
        self.args = args

    @staticmethod
    def parser() -> argparse.ArgumentParser:
        ap = argparse.ArgumentParser(description=__doc__)
        ap.add_argument("--model", choices=["ar", "block", "set"], required=True)
        ap.add_argument("--data", default="data/TinyStories",
                        help="token stream directory (train.bin, val.bin) or HF save_to_disk path; "
                             "ignored with --stream-dataset")
        ap.add_argument("--dataset", default="roneneldan/TinyStories",
                        help="Hugging Face dataset id; loaded from dataset/<name> when present, "
                             "otherwise downloaded and saved there")
        ap.add_argument("--stream-dataset", action="store_true",
                        help="stream from the Hub and pack documents into --seq-len windows "
                             "(text, plus title and part when present; no local cache)")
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
        ap.add_argument("--weight-tying", action=argparse.BooleanOptionalAction, default=False,
                        help="share the token embedding and the output projection (default: off)")
        ap.add_argument("--block-size", type=int, default=4, help="block diffusion block size / pad multiple")
        ap.add_argument("-S", type=float, default=8, help="set diffusion: max tokens predicted in parallel")
        ap.add_argument("--nov", type=float, default=None, help="set diffusion: max lookahead (default 2*S)")
        ap.add_argument("--workers", type=int, default=2,
                        help="DataLoader workers (forced to 0 with --stream-dataset)")
        ap.add_argument("--amp", action="store_true", help="bfloat16 autocast (needs Ampere or newer)")
        ap.add_argument("--patience", type=int, default=None, help="early stopping patience in epochs (default: off, fixed budget)")
        ap.add_argument("--seed", type=int, default=0)
        return ap

    def run(self) -> None:
        a = self.args
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        torch.set_float32_matmul_precision("high")

        data = Path(a.data)
        token_stream = (
            not a.stream_dataset
            and (data / "train.bin").is_file()
            and (data / "val.bin").is_file()
        )
        if token_stream:
            meta = load_stream_meta(data)
            tok, a.tokenizer = load_stream_tokenizer(data, a.tokenizer, meta=meta)
            # Hub id from prepare_data; wins over the CLI default when present.
            if meta.get("dataset"):
                a.dataset = meta["dataset"]
        else:
            tok = load_hf_tokenizer(a.tokenizer)

        loaders = Loaders(a)
        if a.stream_dataset:
            train, val = loaders.stream(tok)
            steps_per_epoch = a.steps_per_epoch
        elif token_stream:
            train, val = loaders.window(data)
            steps_per_epoch = a.steps_per_epoch
        else:
            train, val, steps_per_epoch = loaders.documents(tok)

        vocab = len(tok)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        steps = a.epochs * steps_per_epoch

        model, kwargs = build_model(
            tok,
            model=a.model,
            d_model=a.d_model,
            heads=a.heads,
            layers=a.layers,
            seq_len=a.seq_len,
            dropout=a.dropout,
            weight_tying=a.weight_tying,
            block_size=a.block_size,
            S=a.S,
            nov=a.nov,
        )
        n_params = sum(p.numel() for p in model.parameters())
        log.info("model=%s params=%.2fM device=%s steps=%d train_batches/epoch=%d",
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
        log.info("best val loss %.4f", best)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    Train(Train.parser().parse_args(argv)).run()


if __name__ == "__main__":
    main()
