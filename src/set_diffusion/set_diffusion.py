from typing import Tuple
import torch
import torch.nn.functional as F

def order_sampler(B: int, L: int, w: float, k: float) -> torch.Tensor:
    # compute the offset for each pisition in the sequence
    l = torch.arange(L, dtype=torch.float32)
    a = (l/(L - 1)) * (1 - w)

    # uniform noise of shape (B, L)
    u = torch.rand(B, L)

    # turn it into reveal times 
    R = a + w* u.pow(1/k)

    # sort the reveal times to get the order of the tokens
    order = torch.argsort(R, dim=1)
    return order

def get_wk(L: int, S, Nov):
    C = S / 2
    w = Nov/(L + Nov)
    if L * w - C <= 0:
        raise ValueError("Lw - C must be strictly greater than 0.")
    k = C / ((L * w) - C)
    return w, k


def input_builder(x: torch.Tensor, order: torch.Tensor, mask_id: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = x.size(0)
    x_perm = x[torch.arange(B, device=x.device).unsqueeze(1), order]
    targets = x_perm

    inputs_1 = x_perm
    inputs_2 = torch.full_like(x_perm, mask_id)
    inputs = torch.cat((inputs_1, inputs_2), dim=1)

    position_ids = torch.cat((order, order), dim=1)

    return inputs, targets, position_ids


def attention_mask_builder(L: int) -> torch.Tensor:
    # Create a lower triangular matrix of shape (L, L)
    up_left = torch.tril(torch.ones(L, L))
    up_right = torch.zeros(L, L)
    down_left = torch.tril(torch.ones(L, L), diagonal=-1)
    down_right = torch.diag(torch.ones(L), diagonal=0)
    return torch.cat((torch.cat((up_left, up_right), dim=1), torch.cat((down_left, down_right), dim=1)), dim=0).to(torch.bool)

def set_diffusion_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """CE on mask-query logits; if token_mask is set, average over valid (non-pad) positions only."""
    L = targets.size(1)
    # (B, L, V): mask-query outputs
    q = logits[:, L:]
    if token_mask is None:
        return F.cross_entropy(q.reshape(-1, q.size(-1)), targets.reshape(-1))
    loss = F.cross_entropy(q.reshape(-1, q.size(-1)), targets.reshape(-1), reduction="none")
    m = token_mask.reshape(-1).to(dtype=loss.dtype)
    return (loss * m).sum() / m.sum().clamp_min(1.0)



#if __name__ == "__main__":
#    B = 10
#    L = 10
#    w = 1/L 
#    k = 1
#
#    order = order_sampler(B, L, w, k)
#    print(order)
#
#    inputs, targets, position_ids = input_builder(torch.randint(0, 100, (B, L)), order, 99)
#    print(inputs)
#    print(targets)
#    print(position_ids)
#
#    print(attention_mask_builder(L))
#    cos, sin = rope_cache(head_dim=8, max_pos=10)
#    x = torch.randn(2, 4, 5, 8)                    
#    pos = torch.zeros(2, 5, dtype=torch.long)    
#    print(torch.allclose(apply_rope(x, cos, sin, pos), x))
#
#    q = torch.randn(1, 1, 1, 8)
#    k = torch.randn(1, 1, 1, 8)
#
#    def score(pq, pk):
#        pq, pk = torch.tensor([[pq]]), torch.tensor([[pk]])
#        return (apply_rope(q, cos, sin, pq) * apply_rope(k, cos, sin, pk)).sum()
#
#    print(score(5, 2), score(8, 5)) # equal
#    print(score(5, 2), score(5, 3)) # different



