from __future__ import annotations
from typing import Optional
import torch
import torch.nn.functional as F
from torch import nn

class MLP(nn.Module):

    def __init__(self, width: int, expand_ratio: int=4) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, width * expand_ratio)
        self.fc2 = nn.Linear(width * expand_ratio, width)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation(self.fc1(x)))

def _attention_mask(key_padding_mask: Optional[torch.Tensor], dtype: torch.dtype) -> Optional[torch.Tensor]:
    """Convert a [B, K] validity mask into an additive SDPA mask."""
    if key_padding_mask is None:
        return None
    if key_padding_mask.ndim != 2 or key_padding_mask.dtype != torch.bool:
        raise ValueError('key_padding_mask must be a boolean tensor with shape [B, K]')
    if not torch.all(key_padding_mask.any(dim=1)):
        raise ValueError('every batch item must contain at least one valid key/value token')
    mask = torch.zeros(key_padding_mask.shape[0],
        1,
        1,
        key_padding_mask.shape[1],
        dtype=dtype,
        device=key_padding_mask.device)
    return mask.masked_fill(~key_padding_mask[:, None, None, :], float('-inf'))

class MultiHeadCrossAttention(nn.Module):

    def __init__(self, width: int, heads: int, qkv_bias: bool=False, qk_norm: bool=True) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError('width must be divisible by heads')
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.q_proj = nn.Linear(width, width, bias=qkv_bias)
        self.kv_proj = nn.Linear(width, width * 2, bias=qkv_bias)
        self.out_proj = nn.Linear(width, width)
        self.q_norm = nn.LayerNorm(self.head_dim,
            elementwise_affine=True,
            eps=1e-06) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim,
            elementwise_affine=True,
            eps=1e-06) if qk_norm else nn.Identity()

    def forward(self,
        query: torch.Tensor,
        data: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        (batch, num_queries, _) = query.shape
        num_data = data.shape[1]
        q = self.q_proj(query).reshape(batch, num_queries, self.heads, self.head_dim)
        kv = self.kv_proj(data).reshape(batch, num_data, self.heads, 2 * self.head_dim)
        (k, v) = kv.chunk(2, dim=-1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        attended = F.scaled_dot_product_attention(q,
            k,
            v,
            attn_mask=_attention_mask(key_padding_mask,
            q.dtype))
        attended = attended.transpose(1, 2).reshape(batch, num_queries, self.width)
        return self.out_proj(attended)

class ResidualCrossAttentionBlock(nn.Module):

    def __init__(self,
        width: int,
        heads: int,
        qkv_bias: bool=False,
        qk_norm: bool=True,
        mlp_expand_ratio: int=4) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(width, elementwise_affine=True, eps=1e-06)
        self.data_norm = nn.LayerNorm(width, elementwise_affine=True, eps=1e-06)
        self.mlp_norm = nn.LayerNorm(width, elementwise_affine=True, eps=1e-06)
        self.attention = MultiHeadCrossAttention(width, heads, qkv_bias, qk_norm)
        self.mlp = MLP(width, mlp_expand_ratio)

    def forward(self,
        query: torch.Tensor,
        data: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        query = query + self.attention(self.query_norm(query), self.data_norm(data), key_padding_mask)
        return query + self.mlp(self.mlp_norm(query))

class MultiHeadSelfAttention(nn.Module):

    def __init__(self, width: int, heads: int, qkv_bias: bool=False, qk_norm: bool=True) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError('width must be divisible by heads')
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.qkv_proj = nn.Linear(width, width * 3, bias=qkv_bias)
        self.out_proj = nn.Linear(width, width)
        self.q_norm = nn.LayerNorm(self.head_dim,
            elementwise_affine=True,
            eps=1e-06) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim,
            elementwise_affine=True,
            eps=1e-06) if qk_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        (batch, length, _) = x.shape
        qkv = self.qkv_proj(x).reshape(batch, length, self.heads, 3 * self.head_dim)
        (q, k, v) = qkv.chunk(3, dim=-1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).reshape(batch, length, self.width)
        return self.out_proj(attended)

class ResidualSelfAttentionBlock(nn.Module):

    def __init__(self,
        width: int,
        heads: int,
        qkv_bias: bool=False,
        qk_norm: bool=True,
        mlp_expand_ratio: int=4) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(width, elementwise_affine=True, eps=1e-06)
        self.mlp_norm = nn.LayerNorm(width, elementwise_affine=True, eps=1e-06)
        self.attention = MultiHeadSelfAttention(width, heads, qkv_bias, qk_norm)
        self.mlp = MLP(width, mlp_expand_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.mlp(self.mlp_norm(x))

class Transformer(nn.Module):

    def __init__(self, width: int, layers: int, heads: int, qkv_bias: bool=False, qk_norm: bool=True) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([ResidualSelfAttentionBlock(width,
            heads,
            qkv_bias,
            qk_norm) for _ in range(layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x
