import torch.nn as nn
import torch.nn.functional as F
from core.rope import apply_rotary

class Attention(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        assert d % h == 0
        self.h = h
        # W_q, W_k, W_v in one matrix
        self.qkv = nn.Linear(d, 3 * d, bias=False)   
        # mixes the heads back together
        self.proj = nn.Linear(d, d, bias=False)      

    def forward(self, x, cos, sin, pos, mask):
        # x: (B, T, D), pos: (B, T), mask: (T, T) bool, True = may attend
        B, T, D = x.shape
        # We separate the D dimension into h heads, each of size hd = D/h. self.qkv(x) computes the queries, keys,
        # and values for all heads in one go. We then reshape and permute the result to get separate tensors
        # for q, k, and v at the same time
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        # Gather angles once and rotate Q and K in the activation dtype.
        if pos.dim() == 1:
            pos = pos.unsqueeze(0)
        cos = cos[pos]
        sin = sin[pos]
        if cos.dtype != q.dtype:
            cos = cos.to(dtype=q.dtype)
            sin = sin.to(dtype=q.dtype)
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        # (B, h, T, hd)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)   
        # glue the heads back together
        y = y.transpose(1, 2).reshape(B, T, D)       
        return self.proj(y)