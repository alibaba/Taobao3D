"""Within-cell rank embeddings used by the coordinate decoder."""
from __future__ import annotations
import math
import torch
from torch import nn
from .embeddings import FourierEmbedder
SLOT_SCHEMES = ('sinusoidal', 'fixed_denominator', 'count_norm', 'learned')

class SlotEncoder(nn.Module):

    def __init__(self,
        scheme: str='sinusoidal',
        max_index: int=2048,
        pe_dim: int=32,
        denominator: float=10.0,
        num_freqs: int=4,
        include_pi: bool=False) -> None:
        super().__init__()
        if scheme not in SLOT_SCHEMES:
            raise ValueError(f'unknown slot scheme {scheme!r}, expected one of {SLOT_SCHEMES}')
        if max_index <= 1:
            raise ValueError('max_index must be greater than 1')
        self.scheme = scheme
        self.max_index = max_index
        self.denominator = denominator
        if scheme == 'sinusoidal':
            if pe_dim <= 0 or pe_dim % 2 != 0:
                raise ValueError('pe_dim must be a positive even number')
            omega = torch.exp(torch.linspace(math.log(2.0 * math.pi / max_index),
                math.log(math.pi),
                pe_dim // 2))
            self.register_buffer('omega', omega, persistent=False)
            self.out_dim = pe_dim + 2
        elif scheme == 'learned':
            self.table = nn.Embedding(max_index, pe_dim)
            nn.init.normal_(self.table.weight, std=0.02)
            self.out_dim = pe_dim
        else:
            self.fourier = FourierEmbedder(input_dim=1,
                num_freqs=num_freqs,
                include_input=True,
                include_pi=include_pi)
            self.out_dim = self.fourier.out_dim

    def forward(self,
        slot_rank: torch.Tensor,
        points_per_voxel: torch.Tensor,
        slot_positions: torch.Tensor) -> torch.Tensor:
        """``slot_rank``/``points_per_voxel``: [B, N] int64. ``slot_positions``: [B, N, 1]."""
        dtype = slot_positions.dtype
        if self.scheme == 'count_norm':
            return self.fourier(slot_positions)
        if self.scheme == 'fixed_denominator':
            value = slot_rank.to(dtype)[..., None] / self.denominator
            return self.fourier(value)
        if self.scheme == 'learned':
            return self.table(slot_rank.clamp(max=self.max_index - 1)).to(dtype)
        rank = slot_rank.to(torch.float32)
        phase = rank[..., None] * self.omega
        ramp = (rank / self.max_index)[..., None]
        count = (torch.log1p(points_per_voxel.to(torch.float32)) / math.log1p(self.max_index))[..., None]
        code = torch.cat([phase.sin(), phase.cos(), ramp, count], dim=-1)
        return code.to(dtype)
