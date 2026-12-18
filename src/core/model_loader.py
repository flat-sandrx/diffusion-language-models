"""Build an AR, block, or set model and load a checkpoint written by the train module."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from core.autoregressive import ARTransformer
from core.blockdiffusion import BlockDiffusionTransformer
from core.tokenizer import load_hf_tokenizer
from set_diffusion.set_diffusion import get_wk
from set_diffusion.set_dlm import SetDLM


def build_model(
    tokenizer,
    *,
    model: str,
    d_model: int,
    heads: int,
    layers: int,
    seq_len: int,
    dropout: float = 0.0,
    weight_tying: bool = False,
    block_size: int = 4,
    S: float = 8,
    nov: float | None = None,
):
    """Build AR / block / set with vocab_size = len(tokenizer) after ensure_special_tokens."""
    vocab = len(tokenizer)
    pad_id, mask_id = tokenizer.pad_token_id, tokenizer.mask_token_id
    ff = 4 * d_model
    if model == "ar":
        net = ARTransformer(vocab, d_model=d_model, nhead=heads, num_layers=layers,
                            dim_feedforward=ff, max_seq_len=seq_len, dropout=dropout,
                            norm_first=True, pad_token_id=pad_id, weight_tying=weight_tying)
        return net, {}
    if model == "block":
        net = BlockDiffusionTransformer(block_size, vocab, d_model=d_model, nhead=heads,
                                        num_layers=layers, dim_feedforward=ff, max_seq_len=seq_len,
                                        dropout=dropout, norm_first=True, pad_token_id=pad_id,
                                        mask_token_id=mask_id, weight_tying=weight_tying)
        return net, {}
    w, k = get_wk(seq_len, S, nov if nov is not None else 2 * S)
    net = SetDLM(vocab, pad_token_id=pad_id, mask_token_id=mask_id,
                 d=d_model, h=heads, n_layers=layers, max_pos=seq_len, dropout=dropout,
                 norm_first=True, weight_tying=weight_tying, S=S, nov=nov)
    return net, {"w": w, "k": k, "mask_id": mask_id}


def read_config(path: Path) -> dict:
    """``config.json`` from a checkpoint directory."""
    config_path = Path(path) / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing {config_path}")
    return json.loads(config_path.read_text())


def load_checkpoint(path: Path, model_name: str, device: torch.device):
    """Build the model named by the caller and load ``model.pt`` onto ``device``."""
    cfg = read_config(path)
    cfg.setdefault("weight_tying", False)
    cfg.setdefault("dropout", 0.0)
    cfg.setdefault("block_size", 4)
    cfg.setdefault("S", 8)
    cfg.setdefault("nov", None)
    cfg["model"] = model_name
    tok = load_hf_tokenizer(cfg.get("tokenizer", "gpt2"))
    model, _ = build_model(
        tok,
        model=model_name,
        d_model=cfg["d_model"],
        heads=cfg["heads"],
        layers=cfg["layers"],
        seq_len=cfg["seq_len"],
        dropout=cfg["dropout"],
        weight_tying=cfg["weight_tying"],
        block_size=cfg["block_size"],
        S=cfg["S"],
        nov=cfg["nov"],
    )
    weights = Path(path) / "model.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"missing {weights}")
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    model.to(device).eval()
    return model, tok, cfg
