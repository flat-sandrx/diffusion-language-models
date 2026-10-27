from torch import nn
from .set_diffusion import rope_cache
from .block import Block

class SetDLM(nn.Module):
    def __init__(self, vocab_size: int, d: int = 256, h: int = 4,
                 n_layers: int = 4, max_pos: int = 1024):
        super().__init__()
        # +1 for [MASK]
        self.emb = nn.Embedding(vocab_size + 1, d)          
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(n_layers))
        # final norm before the head
        self.norm = nn.LayerNorm(d)                         
        self.head = nn.Linear(d, vocab_size, bias=False)

        cos, sin = rope_cache(d // h, max_pos)

        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, inputs, position_ids, mask):
        # inputs: (B, T) ids, position_ids: (B, T), mask: (T, T) bool
        # (B, T, D)
        x = self.emb(inputs)
        for block in self.blocks:
            x = block(x, self.cos, self.sin, position_ids, mask)
        # (B, T, vocab_size)
        return self.head(self.norm(x))                      