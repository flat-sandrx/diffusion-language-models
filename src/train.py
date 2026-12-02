"""Train the AR, block diffusion or set diffusion LM under identical conditions.

Same data stream (see prepare_data.py), window length, batch size, number of steps, optimizer,
LR schedule, width/depth and seed for all three; only the model class and its objective differ.

    python src/train.py --model ar|block|set --data data/tinystories --out checkpoints/ar
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup

from transformers import AutoTokenizer

from core.autoregressive import ARTransformer
from core.blockdiffusion import BlockDiffusionTransformer
from core.tokenizer import ensure_special_tokens
from core.training import ModelSaver, Trainer
from set_diffusion.set_diffusion import get_wk
from set_diffusion.set_dlm import SetDLM


class WindowDataset(Dataset):
    """Length-L windows of a flat token stream; random starts if `fixed` is False, else evenly spaced."""

    def __init__(self, path: Path, L: int, n_samples: int, fixed: bool):
        self.path, self.L, self.n, self.fixed = path, L, n_samples, fixed
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.stride = max(1, (len(self.data) - L) // max(n_samples, 1))

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        s = i * self.stride if self.fixed else int(torch.randint(0, len(self.data) - self.L + 1, (1,)))
        return {"input_ids": torch.from_numpy(self.data[s:s + self.L].astype(np.int64))}


def load_tokenizer(name: str = "gpt2"):
    """HF tokenizer with pad/mask guaranteed in-vocab (see ensure_special_tokens)."""
    return ensure_special_tokens(AutoTokenizer.from_pretrained(name))


def build_model(a: argparse.Namespace, tokenizer):
    """Build AR / block / set with vocab_size = len(tokenizer) after ensure_special_tokens."""
    vocab = len(tokenizer)
    pad_id, mask_id = tokenizer.pad_token_id, tokenizer.mask_token_id
    ff = 4 * a.d_model
    if a.model == "ar":
        model = ARTransformer(vocab, d_model=a.d_model, nhead=a.heads, num_layers=a.layers,
                              dim_feedforward=ff, max_seq_len=a.seq_len, dropout=a.dropout,
                              norm_first=True, pad_token_id=pad_id)
        return model, {}
    if a.model == "block":
        model = BlockDiffusionTransformer(a.block_size, vocab, d_model=a.d_model, nhead=a.heads,
                                          num_layers=a.layers, dim_feedforward=ff, max_seq_len=a.seq_len,
                                          dropout=a.dropout, norm_first=True, pad_token_id=pad_id,
                                          mask_token_id=mask_id)
        return model, {}
    w, k = get_wk(a.seq_len, a.S, a.nov if a.nov is not None else 2 * a.S)
    model = SetDLM(vocab, pad_token_id=pad_id, mask_token_id=mask_id,
                   d=a.d_model, h=a.heads, n_layers=a.layers, max_pos=a.seq_len, dropout=a.dropout,
                   norm_first=True)
    return model, {"w": w, "k": k, "mask_id": mask_id}


def init_embeddings(model: torch.nn.Module) -> None:
    """Small embedding init: AR/BD tie the output head to the embedding, and the default N(0, 1) gives huge initial logits."""
    emb = model.tok_emb if hasattr(model, "tok_emb") else model.emb
    torch.nn.init.normal_(emb.weight, std=0.02)
    if emb.padding_idx is not None:
        emb.weight.data[emb.padding_idx].zero_()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["ar", "block", "set"], required=True)
    ap.add_argument("--data", default="data/tinystories")
    ap.add_argument("--out", required=True, help="output directory (model.pt, metrics.json, config.json)")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20, help="validation happens after each epoch")
    ap.add_argument("--steps-per-epoch", type=int, default=1000)
    ap.add_argument("--val-batches", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of steps")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("-d", "--d-model", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--block-size", type=int, default=4, help="block diffusion block size")
    ap.add_argument("-S", type=float, default=8, help="set diffusion: max tokens predicted in parallel")
    ap.add_argument("--nov", type=float, default=None, help="set diffusion: max lookahead (default 2*S)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--amp", action="store_true", help="bfloat16 autocast (needs Ampere or newer)")
    ap.add_argument("--patience", type=int, default=None, help="early stopping patience in epochs (default: off, fixed budget)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_float32_matmul_precision("high")

    data = Path(a.data)
    meta = json.loads((data / "meta.json").read_text())
    tok = load_tokenizer(meta.get("tokenizer", "gpt2"))
    vocab = len(tok)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    steps = a.epochs * a.steps_per_epoch
    train = DataLoader(WindowDataset(data / "train.bin", a.seq_len, a.steps_per_epoch * a.batch_size, False),
                       batch_size=a.batch_size, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    val = DataLoader(WindowDataset(data / "val.bin", a.seq_len, a.val_batches * a.batch_size, True),
                     batch_size=a.batch_size, num_workers=a.workers)

    model, kwargs = build_model(a, tok)
    init_embeddings(model)
    n_params = sum(p.numel() for p in model.parameters())
    logging.info("model=%s params=%.2fM device=%s steps=%d tokens/step=%d total tokens=%.1fM",
                 a.model, n_params / 1e6, device, steps, a.batch_size * a.seq_len,
                 steps * a.batch_size * a.seq_len / 1e6)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({
        **vars(a), **kwargs,
        "tokenizer": meta.get("tokenizer", "gpt2"),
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
