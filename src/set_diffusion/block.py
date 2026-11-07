
from torch import nn
from .attention import Attention

class Block(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.attn = Attention(d, h)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Linear(4 * d, d),
        )

    def forward(self, x, cos, sin, pos, mask):
        x = x + self.attn(self.n1(x), cos, sin, pos, mask)
        x = x + self.mlp(self.n2(x))
        return x