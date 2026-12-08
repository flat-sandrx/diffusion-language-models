"""Tokenizers for AR / block / set LMs (letter, huffman, Hugging Face)."""

from __future__ import annotations

from typing import Any
import numpy as np
import torch


def ensure_special_tokens(tokenizer: Any) -> Any:
    """Force `pad_token` to `[PAD]` and ensure `mask_token` exists.

    Returns the same tokenizer for chaining.
    """
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    if tokenizer.mask_token is None:
        tokenizer.add_special_tokens({"mask_token": "[MASK]"})
    return tokenizer


def load_hf_tokenizer(name: str = "gpt2"):
    """HF tokenizer with pad/mask guaranteed in-vocab (see ensure_special_tokens)."""
    from transformers import AutoTokenizer

    return ensure_special_tokens(AutoTokenizer.from_pretrained(name))


def tokenize_with_eos(tokenizer: Any, batch: dict[str, Any], seq_len: int) -> dict[str, Any]:
    """Truncate each document to ``seq_len - 1`` and append EOS (pad elsewhere)."""
    out = tokenizer(
        batch["text"],
        truncation=True,
        max_length=seq_len - 1,
        padding=False,
    )
    eos = tokenizer.eos_token_id
    out["input_ids"] = [ids + [eos] for ids in out["input_ids"]]
    out["attention_mask"] = [m + [1] for m in out["attention_mask"]]
    return out


DEFAULT_HUFFMAN_VOCAB = 512
TOKENIZER_KINDS = ("letter", "hf", "huffman")
DEFAULT_HF_NAME = "gpt2"


def _merge_pair(ids: np.ndarray, x: int, y: int, new: int) -> np.ndarray:
    """Replace the non-overlapping, left-to-right occurrences of (x, y) in ids by new."""
    idx = np.flatnonzero((ids[:-1] == x) & (ids[1:] == y))
    if len(idx) == 0:
        return ids
    if x == y:  # in a run xxx only every other pair can merge
        run_start = np.concatenate(([True], np.diff(idx) != 1))
        start_of = np.maximum.accumulate(np.where(run_start, np.arange(len(idx)), 0))
        idx = idx[(np.arange(len(idx)) - start_of) % 2 == 0]
    keep = np.ones(len(ids), dtype=bool)
    keep[idx + 1] = False
    ids = ids.copy()
    ids[idx] = new
    return ids[keep]


class Tokenizer:
    """Letter, Huffman, or Hugging Face tokenizer. One instance owns its vocabulary."""

    def __init__(self):
        self.kind = "letter"
        self.tokens_to_ids: dict = {}
        self.ids_to_tokens: dict = {}
        self.vocab_size = 0
        self.mask_id = None
        self.pad_id = None
        self.hf = None
        self.hf_name = None
        self.chars = None  # base characters (ids 0..len-1) when kind == "huffman"
        self.merges = None  # (a, b) id pairs; merge i creates the id len(chars) + i
        self.token_strs = None  # id -> text
        self.char_ids = None  # char -> id

    @classmethod
    def from_config(cls, config: dict, dataset: str | None = None) -> Tokenizer:
        """Build from a ``config()`` dict. Letter and Huffman need ``dataset``."""
        tok = cls()
        kind = config["type"]
        if kind == "hf":
            tok._init_hf(config.get("name") or DEFAULT_HF_NAME)
        elif kind == "huffman":
            if dataset is None:
                raise ValueError("The huffman tokenizer needs the dataset to learn its tokens.")
            tok._init_huffman(dataset, config.get("vocab") or DEFAULT_HUFFMAN_VOCAB)
        elif kind == "letter":
            if dataset is None:
                raise ValueError("The letter tokenizer needs the dataset to build its vocabulary.")
            tok._init_letter(dataset)
        else:
            raise ValueError(f"Unknown tokenizer type {kind!r}; expected one of {TOKENIZER_KINDS}.")
        return tok

    @classmethod
    def load(cls, path: str, config: dict | None = None) -> Tokenizer:
        """Load a checkpoint tokenizer. ``config`` is its saved ``config()`` (letter if None)."""
        tok = cls()
        if config is not None and config["type"] == "hf":
            tok._init_hf(config.get("name") or DEFAULT_HF_NAME)
            return tok
        if config is not None and config["type"] == "huffman":
            if "chars" in config:
                tok._set_huffman(config["chars"], config["merges"])
            else:  # checkpoints saved with the dictionary in tokenizer.pt
                tok._set_huffman(**torch.load(path))
            return tok
        tok.kind, tok.hf, tok.hf_name = "letter", None, None
        (
            tok.tokens_to_ids,
            tok.ids_to_tokens,
            tok.vocab_size,
            tok.mask_id,
            tok.pad_id,
        ) = torch.load(path)
        return tok

    def config(self) -> dict:
        """Description of this tokenizer, stored in the checkpoint config."""
        self._check()
        if self.kind == "hf":
            return {"type": "hf", "name": self.hf_name}
        if self.kind == "huffman":
            return {
                "type": "huffman",
                "vocab": self.vocab_size,
                "chars": self.chars,
                "merges": [list(m) for m in self.merges],
            }
        return {"type": "letter"}

    def save(self, path: str) -> None:
        """Save a letter vocabulary. Huffman lives in ``config()``; Hugging Face is rebuilt from its name."""
        self._check()
        if self.kind in ("hf", "huffman"):
            return
        torch.save(
            (self.tokens_to_ids, self.ids_to_tokens, self.vocab_size, self.mask_id, self.pad_id),
            path,
        )

    def encode_text(self, text: str) -> torch.Tensor:
        """Encode a string (one id per letter for the letter tokenizer)."""
        self._check()
        if self.kind == "hf":
            return torch.tensor(self.hf(text, add_special_tokens=False)["input_ids"], dtype=torch.long)
        if self.kind == "huffman":
            ids = np.array([self.char_ids[c] for c in text], dtype=np.int64)
            for i, (x, y) in enumerate(self.merges):
                ids = _merge_pair(ids, x, y, len(self.chars) + i)
            return torch.from_numpy(ids)
        return self._encode_letters(list(text))

    def decode_text(self, ids: torch.Tensor) -> str:
        """Decode ids to a string. Pad and mask show as their names."""
        self._check()
        if self.kind == "hf":
            return "".join(
                "[MASK]" if i == self.mask_id else "[PAD]" if i == self.pad_id else self.hf.decode([i])
                for i in ids.tolist()
            )
        if self.kind == "huffman":
            return "".join(self.token_strs[i] for i in ids.tolist())
        return "".join(self._decode_letters(ids))

    def _check(self) -> None:
        ready = {"hf": self.hf is not None, "huffman": self.merges is not None}.get(
            self.kind, bool(self.tokens_to_ids)
        )
        if not ready:
            raise ValueError("Tokenizer has not been initialized.")

    def _append_special(self, name: str) -> int:
        """Append an in-vocab special to the letter or Huffman maps and return its id."""
        tid = self.vocab_size
        self.ids_to_tokens[tid] = name
        self.tokens_to_ids[name] = tid
        if self.token_strs is not None:
            self.token_strs.append(name)
        self.vocab_size += 1
        return tid

    def _clear_huffman(self) -> None:
        self.chars = self.merges = self.token_strs = self.char_ids = None

    def _init_letter(self, dataset: str) -> None:
        """One token per character, plus in-vocab [PAD] and [MASK].

        This reads the whole dataset, so it is only for small examples.
        """
        self.kind, self.hf, self.hf_name = "letter", None, None
        self._clear_huffman()
        self.tokens_to_ids = {c: i for i, c in enumerate(sorted(set(dataset)))}
        self.ids_to_tokens = {v: k for k, v in self.tokens_to_ids.items()}
        self.vocab_size = len(self.tokens_to_ids)
        self.pad_id = self._append_special("[PAD]")
        self.mask_id = self._append_special("[MASK]")

    def _init_hf(self, name: str = DEFAULT_HF_NAME) -> None:
        """A pretrained transformers tokenizer with in-vocab pad and mask."""
        self.hf = load_hf_tokenizer(name)
        self.hf_name, self.kind = name, "hf"
        self._clear_huffman()
        self.tokens_to_ids, self.ids_to_tokens = {}, {}
        self.vocab_size = len(self.hf)
        self.pad_id = self.hf.pad_token_id
        self.mask_id = self.hf.mask_token_id

    def _set_huffman(self, chars: list[str], merges: list[tuple[int, int]]) -> None:
        self.kind, self.hf, self.hf_name = "huffman", None, None
        self.chars, self.merges = list(chars), [tuple(m) for m in merges]
        self.char_ids = {c: i for i, c in enumerate(self.chars)}
        self.token_strs = list(self.chars)
        for x, y in self.merges:
            self.token_strs.append(self.token_strs[x] + self.token_strs[y])
        self.tokens_to_ids = {s: i for i, s in enumerate(self.token_strs)}
        self.ids_to_tokens = {i: s for i, s in enumerate(self.token_strs)}
        self.vocab_size = len(self.token_strs)
        self.pad_id = self._append_special("[PAD]")
        self.mask_id = self._append_special("[MASK]")

    def _init_huffman(self, dataset: str, vocab: int = DEFAULT_HUFFMAN_VOCAB) -> None:
        """Learn tokens that are repeated character sequences, merged bottom-up by frequency.

        Starting from the characters, the most frequent adjacent pair of tokens is
        merged into one new token, repeatedly (like Huffman's merging of the rarest
        symbols, but on neighbours; this is BPE), until the vocabulary has `vocab`
        tokens or no pair repeats. Frequent sequences like "the " become a single token.
        """
        chars = sorted(set(dataset))
        if not chars:
            raise ValueError("Cannot learn tokens from an empty dataset.")
        char_ids = {c: i for i, c in enumerate(chars)}
        ids = np.array([char_ids[c] for c in dataset], dtype=np.int64)
        merges = []
        while len(chars) + len(merges) < vocab and len(ids) > 1:
            n = len(chars) + len(merges)
            counts = np.bincount(ids[:-1] * n + ids[1:], minlength=n * n)
            best = int(counts.argmax())
            if counts[best] < 2:
                break
            x, y = divmod(best, n)
            merges.append((x, y))
            ids = _merge_pair(ids, x, y, n)
        self._set_huffman(chars, merges)

    def _encode_letters(self, tokens: list[str]) -> torch.Tensor:
        if not self.tokens_to_ids:
            raise ValueError("Tokenizer has not been initialized.")
        return torch.tensor([self.tokens_to_ids[t] for t in tokens], dtype=torch.long)

    def _decode_letters(self, ids: torch.Tensor) -> list[str]:
        if not self.ids_to_tokens:
            raise ValueError("Tokenizer has not been initialized.")
        return [self.ids_to_tokens[i] for i in ids.tolist()]
