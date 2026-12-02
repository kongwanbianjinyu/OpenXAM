"""How a future quantity is read out of the tokens of a stream."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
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


class _MixBlock(nn.Module):
    """The tokens read each other, then pass through an MLP (pre-norm)."""

    def __init__(self, dim: int, heads: int, ffn_dim: int, dropout: float, eps: float):
        super().__init__()
        if dim % heads:
            raise ValueError(f"A width of {dim} does not split into {heads} heads.")
        self.heads, self.dropout = heads, dropout
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))

    def forward(self, x: Tensor, keep: Optional[Tensor]) -> Tensor:
        size, length, dim = x.shape
        h = self.norm1(x)
        q, k, v = (proj(h).view(size, length, self.heads, dim // self.heads).transpose(1, 2) for proj in (self.q, self.k, self.v))
        mask = None if keep is None else keep[:, None, None, :]
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.o(mixed.transpose(1, 2).reshape(size, length, dim))
        return x + self.ffn(self.norm2(x))


class TokenPredictor(nn.Module):
    """One prediction per token of the stream, for every target frame.

    The head of JAM (arXiv 2610.37219): the tokens are projected to ``dim``, mixed by ``depth``
    self-attention blocks and normalized, and one linear layer per target frame maps every token
    to the target at its place. So the target needs one token per token of the stream, on the
    same grid. With ``dim: null`` the tokens keep their width and there is no projection.
    """

    def __init__(
        self,
        hidden_dim: int,
        out_dim: int,
        num_frames: int,
        dim: Optional[int] = None,
        depth: int = 2,
        heads: int = 8,
        ffn_dim: Optional[int] = None,
        dropout: float = 0.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        dim = hidden_dim if dim is None else int(dim)
        self.memory_proj = nn.Identity() if dim == hidden_dim else nn.Linear(hidden_dim, dim)
        self.blocks = nn.ModuleList(
            [_MixBlock(dim, heads, 4 * dim if ffn_dim is None else int(ffn_dim), dropout, eps) for _ in range(depth)]
        )
        self.norm_out = nn.LayerNorm(dim, eps=eps)
        self.out = nn.ModuleList([nn.Linear(dim, out_dim) for _ in range(num_frames)])

    def forward(self, tokens: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """``tokens`` [B, L, hidden_dim] and an optional [B, L] mask of real tokens -> [B, frames * L, out_dim]."""
        keep = None if mask is None else mask.to(dtype=torch.bool)
        x = self.memory_proj(tokens)
        for block in self.blocks:
            x = block(x, keep)
        x = self.norm_out(x)
        return torch.cat([out(x) for out in self.out], dim=1)
