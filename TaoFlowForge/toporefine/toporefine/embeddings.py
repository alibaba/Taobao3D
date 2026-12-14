from __future__ import annotations
import math
import torch
from torch import nn

class FourierEmbedder(nn.Module):
    """Fourier coordinate embedding compatible with the ShapeVAE convention."""

    def __init__(self,
        input_dim: int,
        num_freqs: int=8,
        include_input: bool=True,
        include_pi: bool=False) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError('input_dim must be positive')
        if num_freqs < 0:
            raise ValueError('num_freqs cannot be negative')
        frequencies = 2.0 ** torch.arange(num_freqs, dtype=torch.float32)
        if include_pi:
            frequencies = frequencies * math.pi
        self.register_buffer('frequencies', frequencies, persistent=False)
        self.input_dim = input_dim
        self.num_freqs = num_freqs
        self.include_input = include_input
        self.out_dim = input_dim * (2 * num_freqs + int(include_input or num_freqs == 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.input_dim:
            raise ValueError(f'expected input dimension {self.input_dim}, got tensor shape {tuple(x.shape)}')
        if self.num_freqs == 0:
            return x
        phase = (x[..., None] * self.frequencies).reshape(*x.shape[:-1], -1)
        encoded = [phase.sin(), phase.cos()]
        if self.include_input:
            encoded.insert(0, x)
        return torch.cat(encoded, dim=-1)
