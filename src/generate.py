"""Sample text from a checkpoint written by the train module (ar, block or set).

    python src/generate.py --model set --prompt "Once upon a time" --tokens 100
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from core.model_loader import load_checkpoint


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["ar", "block", "set"], required=True)
    ap.add_argument("--checkpoint", default=None, help="directory with model.pt and config.json (default checkpoints/<model>)")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--tokens", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=None, help="nucleus threshold; keep the smallest token set with this much mass")
    ap.add_argument(
        "--num-steps",
        type=int,
        default=10,
        help="block diffusion: first-hitting steps per block; each step unmasks one token",
    )
    ap.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="block diffusion tokens denoised together; default is the trained size",
    )
    ap.add_argument(
        "--window",
        type=int,
        default=None,
        help="set diffusion positions predicted together; default is the trained lookahead",
    )
    ap.add_argument(
        "--parallel",
        type=int,
        default=None,
        help="set diffusion tokens kept per step; default is the trained S",
    )
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args(argv)

    ckpt = Path(a.checkpoint or f"checkpoints/{a.model}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.seed is not None:
        torch.manual_seed(a.seed)

    model, tok, _ = load_checkpoint(ckpt, a.model, device)

    ids = tok(a.prompt, return_tensors="pt")["input_ids"].repeat(a.samples, 1).to(device)
    kwargs = dict(max_new_tokens=a.tokens, temperature=a.temperature, top_k=a.top_k, top_p=a.top_p)
    if a.model == "ar":
        out = model.generate(ids, eos_token_id=tok.eos_token_id, **kwargs)
    elif a.model == "block":
        out = model.generate(
            ids, eos_token_id=tok.eos_token_id, num_steps=a.num_steps, block_size=a.block_size, **kwargs,
        )
    else:
        out = model.generate(
            ids, eos_token_id=tok.eos_token_id, window=a.window, parallel=a.parallel, **kwargs,
        )

    for row in out.cpu():
        print(tok.decode(row, skip_special_tokens=True))
        print("-" * 40)


if __name__ == "__main__":
    main()
