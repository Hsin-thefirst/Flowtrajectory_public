import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)

    def split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def memory(self, x):
        k, v = self.kv(x).chunk(2, -1)
        return self.split(k), self.split(v)

    def forward(self, q, memory, allowed=None, bias=None):
        k, v = memory

        empty = None if allowed is None else ~allowed.any(-1)
        if empty is not None:
            allowed = allowed.clone()
            allowed[:, 0] |= empty
        mask = None if allowed is None else allowed[:, None, None, :]
        if bias is not None:
            mask = bias[:, None].to(q.dtype).masked_fill(~mask, float("-inf"))
        x = F.scaled_dot_product_attention(self.split(self.q(q)), k, v, attn_mask=mask)
        if empty is not None:
            x = x.masked_fill(empty[:, None, None, None], 0)
        return self.out(x.transpose(1, 2).flatten(-2))


class Block(nn.Module):
    def __init__(self, d, h, hidden, dual=False, dropout=0.1):
        super().__init__()
        self.self_attn = Attention(d, h)
        self.cross = Attention(d, h) if dual else None
        self.norm_self = nn.LayerNorm(d)
        self.norm_cross = nn.LayerNorm(d) if dual else None
        self.norm_ff = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, valid, context=None, context_valid=None, bias=None):
        if self.cross is not None:
            x = x + self.dropout(
                self.cross(self.norm_cross(x), self.cross.memory(context), context_valid, bias)
            )
        n = self.norm_self(x)
        x = x + self.dropout(self.self_attn(n, self.self_attn.memory(n), valid))
        return x + self.dropout(self.ff(self.norm_ff(x)))


class FutureBlock(nn.Module):
    def __init__(self, d, h, hidden, rank=None):
        super().__init__()
        self.temporal, self.social, self.map = [Attention(d, h) for _ in range(3)]
        self.ff = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))
        if rank is None:
            projection = nn.Linear(d, 12 * d)
            self.modulation = projection
        else:
            if not 0 < rank < d:
                raise ValueError("Modulation rank must be between zero and the hidden width")
            projection = nn.Linear(rank, 12 * d)
            self.modulation = nn.Sequential(nn.Linear(d, rank, bias=False), projection)

        nn.init.zeros_(projection.weight)
        nn.init.zeros_(projection.bias)

    def forward(self, x, condition, active, kv, map_valid, bias):
        b, k, a, s, d = x.shape
        params = self.modulation(condition).unsqueeze(-2).chunk(12, -1)

        def mod(branch):
            shift, scale, gate = params[3 * branch : 3 * branch + 3]
            return F.layer_norm(x, (d,)) * (1 + scale) + shift, gate

        n, g = mod(0)
        q = n.reshape(-1, s, d)
        x = x + g * self.temporal(q, self.temporal.memory(q)).reshape_as(x)
        n, g = mod(1)
        q = n.transpose(2, 3).reshape(-1, a, d)
        visible = active[:, None, None].expand(b, k, s, a).reshape(-1, a)
        social = self.social(q, self.social.memory(q), visible).reshape(b, k, s, a, d)
        x = x + g * social.transpose(2, 3)
        n, g = mod(2)
        x = x + g * self.map(n.reshape(b, -1, d), kv, map_valid, bias).reshape_as(x)
        n, g = mod(3)
        return x + g * self.ff(n)
