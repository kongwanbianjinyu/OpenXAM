"""How a future quantity is read out of the tokens of a stream."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn


class _Block(nn.Module):
    """Queries read the stream's tokens, then each other, then pass through an MLP."""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.norm_cross = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, queries: Tensor, memory: Tensor, pad_mask: Optional[Tensor]) -> Tensor:
        x = self.norm_cross(queries)
        queries = queries + self.cross(x, memory, memory, key_padding_mask=pad_mask, need_weights=False)[0]
        x = self.norm_self(queries)
        queries = queries + self.self_attn(x, x, x, need_weights=False)[0]
        return queries + self.mlp(self.norm_mlp(queries))


class QueryPredictor(nn.Module):
    """Learned queries that read a stream's tokens and output one target token each.

    It needs nothing from a tower except tokens of some width, so it is the same module on
    every backbone. The loss reaches the tower through those tokens.
    """

    def __init__(
        self,
        hidden_dim: int,
        out_dim: int,
        num_queries: int,
        dim: int = 512,
        depth: int = 2,
        heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.memory_proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, dim))
        self.queries = nn.Parameter(torch.randn(num_queries, dim) * 0.02)
        self.blocks = nn.ModuleList([_Block(dim, heads, dropout) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, out_dim)

    def forward(self, tokens: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """``tokens`` [B, L, hidden_dim] and an optional [B, L] mask of real tokens -> [B, K, out_dim]."""
        memory = self.memory_proj(tokens)
        pad_mask = None if mask is None else ~mask.to(dtype=torch.bool)
        queries = self.queries.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        for block in self.blocks:
            queries = block(queries, memory, pad_mask)
        return self.out(self.norm_out(queries))
