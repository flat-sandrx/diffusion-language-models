"""Sample text from a checkpoint written by train.py (ar, block or set).

    python src/generate.py --model set --prompt "Once upon a time" --tokens 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from train import build_model, load_tokenizer


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["ar", "block", "set"], required=True)
    ap.add_argument("--checkpoint", default=None, help="directory with model.pt and config.json (default checkpoints/<model>)")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--tokens", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=None, help="nucleus threshold; keep the smallest token set with this much mass")
    ap.add_argument("--num-steps", type=int, default=10, help="block diffusion: denoising steps per block")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args(argv)

    ckpt = Path(a.checkpoint or f"checkpoints/{a.model}")
    cfg = json.loads((ckpt / "config.json").read_text())
    # Checkpoints saved before weight tying have separate embedding and head matrices.
    cfg.setdefault("weight_tying", False)
    tok = load_tokenizer(cfg.get("tokenizer", "gpt2"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.seed is not None:
        torch.manual_seed(a.seed)

    model, _ = build_model(argparse.Namespace(**{**cfg, "model": a.model}), tok)
    model.load_state_dict(torch.load(ckpt / "model.pt", map_location=device, weights_only=True))
    model.to(device).eval()

    ids = tok(a.prompt, return_tensors="pt")["input_ids"].repeat(a.samples, 1).to(device)
    kwargs = dict(max_new_tokens=a.tokens, temperature=a.temperature, top_k=a.top_k, top_p=a.top_p)
    if a.model == "ar":
        out = model.generate(ids, eos_token_id=tok.eos_token_id, **kwargs)
    elif a.model == "block":
        out = model.generate(ids, eos_token_id=tok.eos_token_id, num_steps=a.num_steps, **kwargs)
    else:
        out = model.generate(ids, eos_token_id=tok.eos_token_id, **kwargs)

    for row in out.cpu():
        print(tok.decode(row, skip_special_tokens=True))
        print("-" * 40)


if __name__ == "__main__":
    main()
