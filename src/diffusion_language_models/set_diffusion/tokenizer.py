import torch


_tokens_to_ids = {}
_ids_to_tokens = {}
vocab_size = 0
mask_id = None

def get_tokenizer():
    global _tokens_to_ids, _ids_to_tokens, vocab_size, mask_id
    if not _tokens_to_ids:
        raise ValueError("Tokenizer has not been initialized.")
    return _tokens_to_ids, _ids_to_tokens, vocab_size, mask_id


def save_tokenizer(path: str):
    """Save the tokenizer to a file."""
    global _tokens_to_ids, _ids_to_tokens, vocab_size, mask_id
    if not _tokens_to_ids:
        raise ValueError("Tokenizer has not been initialized.")
    torch.save((_tokens_to_ids, _ids_to_tokens, vocab_size, mask_id), path)

def load_tokenizer(path: str):
    """Load the tokenizer from a file."""
    global _tokens_to_ids, _ids_to_tokens, vocab_size, mask_id
    _tokens_to_ids, _ids_to_tokens, vocab_size, mask_id = torch.load(path)

def initialize_letter_tokenizer(dataset: str):
    """Tokenize from letters, and add a special token for masking.

    The mask token is only added to the ids→tokens mapping, not the tokens→ids mapping.
    This is because the mask token is not part of the original dataset, and we don't want 
    to assign it an id that could conflict with existing tokens.
    
    This loads the whole dataset so it's only for small examples."""
    global _tokens_to_ids, _ids_to_tokens, vocab_size, mask_id
    _tokens_to_ids = {
        c: i for i, c in enumerate(sorted(set(dataset)))
    }
    _ids_to_tokens = {v: k for k, v in _tokens_to_ids.items()}

    vocab_size = len(_tokens_to_ids)

    # add the special token for masking
    _ids_to_tokens[vocab_size] = "[MASK]"
    mask_id = vocab_size


def encode_tokens(tokens: list[str]) -> torch.Tensor:
    """Encode a list of tokens into a tensor of ids."""
    global _tokens_to_ids
    if not _tokens_to_ids:
        raise ValueError("Tokenizer has not been initialized.")
    return torch.tensor([_tokens_to_ids[t] for t in tokens], dtype=torch.long)

def decode_tokens(ids: torch.Tensor) -> list[str]:
    """Decode a tensor of ids into a list of tokens."""
    global _ids_to_tokens
    if not _ids_to_tokens:
        raise ValueError("Tokenizer has not been initialized.")
    return [_ids_to_tokens[i] for i in ids.tolist()]