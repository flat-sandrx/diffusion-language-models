import argparse
import json
import logging
import math
import shutil
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from core.training import ModelSaver, Trainer
from set_diffusion.set_diffusion import get_wk
from set_diffusion.set_dlm import SetDLM
from core.tokenizer import (
    DEFAULT_HF_NAME,
    DEFAULT_HUFFMAN_VOCAB,
    TOKENIZER_KINDS,
    decode_text,
    encode_text,
    get_tokenizer,
    initialize_tokenizer,
    load_tokenizer,
    save_tokenizer,
    tokenizer_config,
)

CHECKPOINT_DIR = "checkpoints/set_diffusion"


class WindowDataset(Dataset):
    """Random windows of L consecutive ids cut from one long 1D tensor."""

    def __init__(self, data: torch.Tensor, L: int, n_samples: int):
        self.data, self.L, self.n_samples = data, L, n_samples

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, _: int) -> dict[str, torch.Tensor]:
        # len(data) - L + 1 is exclusive, so the last window ends exactly at the end
        s = torch.randint(0, len(self.data) - self.L + 1, (1,)).item()
        return {"input_ids": self.data[s:s + self.L]}


def cuda_supported() -> bool:
    """True if a GPU exists and this torch build ships kernels for its compute capability."""
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    for arch in torch.cuda.get_arch_list():
        if arch.startswith("sm_"):
            a_major, a_minor = divmod(int(arch[3:]), 10)
            if a_major == major and a_minor <= minor:
                return True
    return False


def train(path: str = "tinyshakespear.txt", L: int = 64, w: float | None = None, k: float | None = None,
         epochs: int = 10, steps_per_epoch: int = 300, B: int = 64, lr: float = 3e-4,
         d: int = 128, h: int = 4, n_layers: int = 4, checkpoint_dir: str = CHECKPOINT_DIR,
          S: float | None = None, nov: float | None = None,
          tokenizer: str = "letter", hf_name: str = DEFAULT_HF_NAME,
          huffman_vocab: int = DEFAULT_HUFFMAN_VOCAB):
    text = open(path).read()
    initialize_tokenizer({"type": tokenizer, "name": hf_name, "vocab": huffman_vocab}, text)
    # read the globals AFTER initialization
    _, _, vocab_size, mask_id, pad_id = get_tokenizer()
    data = encode_text(text)

    # w and k not given explicitly come from get_wk(L, S, Nov)
    if w is None or k is None:
        w_wk, k_wk = get_wk(L, 8 if S is None else S, 2 * (8 if S is None else S) if nov is None else nov)
        w, k = w_wk if w is None else w, k_wk if k is None else k
    logging.info("w = %s, k = %s", w, k)
    split = int(0.9 * len(data))

    train = DataLoader(WindowDataset(data[:split], L, steps_per_epoch * B), batch_size=B)
    val = DataLoader(WindowDataset(data[split:], L, 20 * B), batch_size=B)

    device = torch.device("cuda" if cuda_supported() else "cpu")
    model = SetDLM(
        vocab_size,
        pad_token_id=pad_id,
        mask_token_id=mask_id,
        d=d,
        h=h,
        n_layers=n_layers,
        max_pos=L,
        norm_first=True,
    )

    # everything needed to rebuild the model; the weights of the best val epoch go in model.pt
    ckpt = Path(checkpoint_dir)
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(
        json.dumps({"vocab_size": vocab_size, "d": d, "h": h, "n_layers": n_layers, "max_pos": L,
                    "pad_token_id": pad_id, "mask_token_id": mask_id, "norm_first": True,
                    "weight_tying": model.weight_tying,
                    "tokenizer": tokenizer_config(),
                    # mean letters per token on the training text, for the prompt display
                    "avg_token_len": len(text) / len(data)})
    )
    save_tokenizer(str(ckpt / "tokenizer.pt"))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=1e-5)
    trainer = Trainer(opt, None, device, max_grad_norm=1.0)
    return trainer(model, train, val, epochs, ModelSaver(str(ckpt / "model.pt")),
                   w=w, k=k, mask_id=mask_id)


def main(argv: list[str] | None = None) -> None:
    """Train a set diffusion model."""
    ap = argparse.ArgumentParser(description="Train a set diffusion language model on letters.")
    ap.add_argument("--path", default="tinyshakespear.txt", help="training text file")
    ap.add_argument("-L", "--length", type=int, default=64, help="window length L")
    ap.add_argument("-w", type=float, default=None, help="order window w in (0, 1]; default from get_wk")
    ap.add_argument("-k", type=float, default=None, help="order sampler shape k; default from get_wk")
    ap.add_argument("-S", type=float, default=None, help="max sliding-window size S_max (tokens predicted in parallel); default 8")
    ap.add_argument("--nov", type=float, default=None, help="max lookahead N_ov; default 2*S")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps-per-epoch", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("-d", "--d-model", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--tokenizer", choices=TOKENIZER_KINDS, default="letter",
                    help="letter: one token per character; hf: classic pretrained transformers tokenizer; "
                         "huffman: tokens are frequent repeated character sequences, merged by frequency")
    ap.add_argument("--huffman-vocab", type=int, default=DEFAULT_HUFFMAN_VOCAB,
                    help="number of tokens to learn for --tokenizer huffman")
    ap.add_argument("--hf-tokenizer", default=DEFAULT_HF_NAME, help="transformers tokenizer name for --tokenizer hf")
    ap.add_argument("--checkpoint", default=CHECKPOINT_DIR, help="checkpoint directory")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    train(a.path, a.length, a.w, a.k, a.epochs, a.steps_per_epoch, a.batch_size, a.lr,
          a.d_model, a.heads, a.layers, a.checkpoint, a.S, a.nov, a.tokenizer, a.hf_tokenizer, a.huffman_vocab)


class _LiveText:
    """Redraw a block of text in place on a terminal (cursor up over the previous draw)."""

    def __init__(self, stream):
        self.stream, self.rows = stream, 0

    def draw(self, text: str) -> None:
        cols = shutil.get_terminal_size().columns
        if self.rows > 1:
            self.stream.write(f"\x1b[{self.rows - 1}A")
        self.stream.write("\r\x1b[J" + text)
        self.rows = sum(max(1, math.ceil(len(line) / cols)) for line in text.split("\n"))
        self.stream.flush()

    def close(self) -> None:
        self.stream.write("\n")


def prompt(argv: list[str] | None = None) -> None:
    """Continue a text prompt with a trained checkpoint."""
    ap = argparse.ArgumentParser(description="Continue a prompt with a set diffusion checkpoint.")
    ap.add_argument("text", help="prompt to continue (with the letter tokenizer: letters seen during training)")
    ap.add_argument("--checkpoint", default=CHECKPOINT_DIR, help="checkpoint directory")
    ap.add_argument("--tokens", type=int, default=200, help="number of tokens to generate")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--window", type=int, default=None,
                    help="positions that can be predicted at once (default: N_ov of training, else 2*S)")
    ap.add_argument("--parallel", type=int, default=None,
                    help="tokens kept per step (default: S of training, else 4); 1 = one token per step")
    args = ap.parse_args(argv)

    ckpt = Path(args.checkpoint)
    config = json.loads((ckpt / "config.json").read_text())
    if "model" in config:
        # checkpoint from src/train.py: GPT-2 tokens, hyperparameters under other names
        load_tokenizer("", {"type": "hf", "name": "gpt2"})
        S = config.get("S") or 4
        default_window = config.get("nov") or 2 * S
        avg_token_len = 4.0  # GPT-2 tokens are about 4 letters on English text
        config = {
            "vocab_size": config["vocab_size"],
            "d": config["d_model"],
            "h": config["heads"],
            "n_layers": config["layers"],
            "max_pos": config["seq_len"],
            "dropout": config["dropout"],
            "pad_token_id": config["pad_token_id"],
            "mask_token_id": config["mask_token_id"],
            "norm_first": config.get("norm_first", True),
            "weight_tying": config.get("weight_tying", False),
        }
    else:
        # checkpoints saved before the choice existed have no entry: they used letters
        load_tokenizer(str(ckpt / "tokenizer.pt"), config.pop("tokenizer", None))
        avg_token_len = config.pop("avg_token_len", 1.0)
        # separate matrices, same as the train.py checkpoints above
        config.setdefault("weight_tying", False)
        S, default_window = 4, 8
    window = args.window or default_window
    parallel = args.parallel or S
    device = torch.device("cuda" if cuda_supported() else "cpu")
    model = SetDLM(**config)
    model.load_state_dict(torch.load(ckpt / "model.pt", map_location=device))
    model.to(device)

    try:
        ids = encode_text(args.text)
    except KeyError as e:
        ap.error(f"letter {e} was not in the training text")
    live = _LiveText(sys.stdout) if sys.stdout.isatty() else None
    mask = "#" * max(1, round(avg_token_len))  # stands for one position that can be predicted now

    def show(revealed: dict[int, int], queried: list[int]) -> None:
        # text so far, with # at every position of the window that is still open;
        # positions after the window are not shown
        last = max(max(revealed), max(queried, default=-1))
        live.draw("".join(decode_text(torch.tensor([revealed[p]])) if p in revealed else mask
                          for p in range(last + 1)))

    out = model.generate_window(ids[None].to(device), args.tokens, window, parallel,
                                args.temperature, args.top_k, callback=show if live else None)
    final = decode_text(out[0].cpu())
    if live:
        live.draw(final)
        live.close()
    else:
        print(final)


if __name__ == "__main__":
    main(["--batch-size", "30"])
