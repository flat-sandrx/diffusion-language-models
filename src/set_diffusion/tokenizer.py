import numpy as np
import torch


_tokens_to_ids = {}
_ids_to_tokens = {}
vocab_size = 0
mask_id = None

DEFAULT_HUFFMAN_VOCAB = 512
TOKENIZER_KINDS = ("letter", "hf", "huffman")
DEFAULT_HF_NAME = "gpt2"
_kind = "letter"  # which backend is active
_hf = None  # transformers tokenizer when _kind == "hf"
_hf_name = None
_chars = None  # base characters (ids 0..len-1) when _kind == "huffman"
_merges = None  # (a, b) id pairs; merge i creates the id len(_chars) + i
_token_strs = None  # id -> text
_char_ids = None  # char -> id


def _check_initialized():
    ready = {"hf": _hf is not None, "huffman": _merges is not None}.get(_kind, bool(_tokens_to_ids))
    if not ready:
        raise ValueError("Tokenizer has not been initialized.")


def get_tokenizer():
    """(tokens→ids, ids→tokens, vocab_size, mask_id); the maps are empty for the hf tokenizer."""
    _check_initialized()
    return _tokens_to_ids, _ids_to_tokens, vocab_size, mask_id


def tokenizer_config() -> dict:
    """Description of the active tokenizer, to store in the checkpoint config."""
    _check_initialized()
    return {"type": "hf", "name": _hf_name} if _kind == "hf" else (
        {"type": "huffman", "vocab": vocab_size, "chars": _chars, "merges": [list(m) for m in _merges]}
        if _kind == "huffman" else {"type": "letter"})


def initialize_tokenizer(config: dict, dataset: str | None = None):
    """Initialize from a tokenizer_config() dict; the letter vocabulary needs `dataset`."""
    if config["type"] == "hf":
        initialize_hf_tokenizer(config.get("name") or DEFAULT_HF_NAME)
    elif config["type"] == "huffman":
        if dataset is None:
            raise ValueError("The huffman tokenizer needs the dataset to learn its tokens.")
        initialize_huffman_tokenizer(dataset, config.get("vocab") or DEFAULT_HUFFMAN_VOCAB)
    elif config["type"] == "letter":
        if dataset is None:
            raise ValueError("The letter tokenizer needs the dataset to build its vocabulary.")
        initialize_letter_tokenizer(dataset)
    else:
        raise ValueError(f"Unknown tokenizer type {config['type']!r}; expected one of {TOKENIZER_KINDS}.")


def save_tokenizer(path: str):
    """Save the tokenizer to a file."""
    global _tokens_to_ids, _ids_to_tokens, vocab_size, mask_id
    _check_initialized()
    if _kind == "hf":
        return  # rebuilt from its name in the config, nothing to store
    if _kind == "huffman":
        return  # the dictionary lives in the config (tokenizer_config)
    torch.save((_tokens_to_ids, _ids_to_tokens, vocab_size, mask_id), path)

def load_tokenizer(path: str, config: dict | None = None):
    """Load the tokenizer of a checkpoint: `config` is its saved tokenizer_config() (letter if None)."""
    global _tokens_to_ids, _ids_to_tokens, vocab_size, mask_id, _kind, _hf, _hf_name
    if config is not None and config["type"] == "hf":
        initialize_hf_tokenizer(config.get("name") or DEFAULT_HF_NAME)
        return
    if config is not None and config["type"] == "huffman":
        if "chars" in config:
            _set_huffman(config["chars"], config["merges"])
        else:  # checkpoints saved with the dictionary in tokenizer.pt
            _set_huffman(**torch.load(path))
        return
    _kind, _hf, _hf_name = "letter", None, None
    _tokens_to_ids, _ids_to_tokens, vocab_size, mask_id = torch.load(path)

def initialize_letter_tokenizer(dataset: str):
    """Tokenize from letters, and add a special token for masking.

    The mask token is only added to the ids→tokens mapping, not the tokens→ids mapping.
    This is because the mask token is not part of the original dataset, and we don't want 
    to assign it an id that could conflict with existing tokens.
    
    This loads the whole dataset so it's only for small examples."""
    global _tokens_to_ids, _ids_to_tokens, vocab_size, mask_id, _kind, _hf, _hf_name
    _kind, _hf, _hf_name = "letter", None, None
    _reset_huffman()
    _tokens_to_ids = {
        c: i for i, c in enumerate(sorted(set(dataset)))
    }
    _ids_to_tokens = {v: k for k, v in _tokens_to_ids.items()}

    vocab_size = len(_tokens_to_ids)

    # add the special token for masking
    _ids_to_tokens[vocab_size] = "[MASK]"
    mask_id = vocab_size


def initialize_hf_tokenizer(name: str = DEFAULT_HF_NAME):
    """Use the classic pretrained transformers tokenizer `name`, plus an extra mask id.

    The mask id is vocab_size, outside the tokenizer's own vocabulary (the model's
    embedding table has one extra row for it)."""
    global _tokens_to_ids, _ids_to_tokens, vocab_size, mask_id, _kind, _hf, _hf_name
    from transformers import AutoTokenizer

    _hf = AutoTokenizer.from_pretrained(name)
    _hf_name, _kind = name, "hf"
    _reset_huffman()
    _tokens_to_ids, _ids_to_tokens = {}, {}
    vocab_size = len(_hf)
    mask_id = vocab_size


def _reset_huffman():
    global _chars, _merges, _token_strs, _char_ids
    _chars = _merges = _token_strs = _char_ids = None


def _set_huffman(chars: list[str], merges: list[tuple[int, int]]):
    global _tokens_to_ids, _ids_to_tokens, vocab_size, mask_id, _kind, _hf, _hf_name
    global _chars, _merges, _token_strs, _char_ids
    _kind, _hf, _hf_name = "huffman", None, None
    _chars, _merges = list(chars), [tuple(m) for m in merges]
    _char_ids = {c: i for i, c in enumerate(_chars)}
    _token_strs = list(_chars)
    for x, y in _merges:
        _token_strs.append(_token_strs[x] + _token_strs[y])
    _tokens_to_ids, _ids_to_tokens = {}, {}
    vocab_size = len(_token_strs)
    mask_id = vocab_size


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


def initialize_huffman_tokenizer(dataset: str, vocab: int = DEFAULT_HUFFMAN_VOCAB):
    """Learn tokens that are repeated character sequences, merged bottom-up by frequency.

    Starting from the characters, the most frequent adjacent pair of tokens is
    merged into one new token, repeatedly (like Huffman's merging of the rarest
    symbols, but on neighbours; this is BPE), until the vocabulary has `vocab`
    tokens or no pair repeats. Frequent sequences like "the " become a single token."""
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
    _set_huffman(chars, merges)


def encode_text(text: str) -> torch.Tensor:
    """Encode a string with the active tokenizer (one id per letter for the letter tokenizer)."""
    _check_initialized()
    if _kind == "hf":
        return torch.tensor(_hf(text, add_special_tokens=False)["input_ids"], dtype=torch.long)
    if _kind == "huffman":
        ids = np.array([_char_ids[c] for c in text], dtype=np.int64)
        for i, (x, y) in enumerate(_merges):
            ids = _merge_pair(ids, x, y, len(_chars) + i)
        return torch.from_numpy(ids)
    return encode_tokens(list(text))


def decode_text(ids: torch.Tensor) -> str:
    """Decode ids to a string with the active tokenizer; the mask id shows as [MASK]."""
    _check_initialized()
    if _kind == "hf":
        return "".join(
            "[MASK]" if i == mask_id else _hf.decode([i]) for i in ids.tolist()
        )
    if _kind == "huffman":
        return "".join("[MASK]" if i == mask_id else _token_strs[i] for i in ids.tolist())
    return "".join(decode_tokens(ids))


def encode_tokens(tokens: list[str]) -> torch.Tensor:
    """Encode a list of letters into a tensor of ids (letter tokenizer only)."""
    if _kind != "letter":
        raise ValueError("encode_tokens is for the letter tokenizer; use encode_text.")
    if not _tokens_to_ids:
        raise ValueError("Tokenizer has not been initialized.")
    return torch.tensor([_tokens_to_ids[t] for t in tokens], dtype=torch.long)

def decode_tokens(ids: torch.Tensor) -> list[str]:
    """Decode a tensor of ids into a list of tokens."""
    if _kind != "letter":
        raise ValueError("decode_tokens is for the letter tokenizer; use decode_text.")
    if not _ids_to_tokens:
        raise ValueError("Tokenizer has not been initialized.")
    return [_ids_to_tokens[i] for i in ids.tolist()]