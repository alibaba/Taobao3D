from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence, Tuple
from .slot_encoders import SLOT_SCHEMES

def _triple(value: Sequence[float], name: str) -> Tuple[float, float, float]:
    if len(value) != 3:
        raise ValueError(f'{name} must contain exactly three values, got {value!r}')
    return (float(value[0]), float(value[1]), float(value[2]))

@dataclass(frozen=True)
class ModelConfig:
    """Architecture parameters required to load inference weights."""
    num_latents: int = 1024
    width: int = 960
    heads: int = 15
    encoder_num_stages: int = 3
    encoder_cross_layers_per_stage: int = 1
    encoder_self_layers_per_stage: int = 8
    decoder_cross_layers: int = 9
    num_freqs: int = 8
    slot_num_freqs: int = 4
    slot_encoding: str = 'sinusoidal'
    slot_max_index: int = 2048
    slot_pe_dim: int = 32
    slot_denominator: float = 10.0
    include_pi: bool = False
    qkv_bias: bool = False
    qk_norm: bool = True
    offset_head_layers: int = 2
    voxel_resolution: int = 64
    bounds_min: Tuple[float, float, float] = (-1.0, -1.0, -1.0)
    bounds_max: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    query_chunk_size: int = 2048

    def __post_init__(self) -> None:
        object.__setattr__(self, 'bounds_min', _triple(self.bounds_min, 'bounds_min'))
        object.__setattr__(self, 'bounds_max', _triple(self.bounds_max, 'bounds_max'))
        if self.num_latents <= 0:
            raise ValueError('num_latents must be positive')
        if self.width <= 0 or self.heads <= 0 or self.width % self.heads != 0:
            raise ValueError('width must be positive and divisible by heads')
        if self.encoder_num_stages <= 0:
            raise ValueError('encoder_num_stages must be positive')
        if self.encoder_cross_layers_per_stage <= 0:
            raise ValueError('encoder_cross_layers_per_stage must be positive')
        if self.encoder_self_layers_per_stage < 0:
            raise ValueError('encoder_self_layers_per_stage cannot be negative')
        if self.decoder_cross_layers <= 0:
            raise ValueError('decoder_cross_layers must be positive')
        if self.offset_head_layers <= 0:
            raise ValueError('offset_head_layers must be positive')
        if self.voxel_resolution <= 0:
            raise ValueError('voxel_resolution must be positive')
        if self.query_chunk_size <= 0:
            raise ValueError('query_chunk_size must be positive')
        if any((hi <= lo for (lo, hi) in zip(self.bounds_min, self.bounds_max))):
            raise ValueError('every bounds_max value must be larger than bounds_min')
        if self.slot_encoding not in SLOT_SCHEMES:
            raise ValueError(f'slot_encoding must be one of {SLOT_SCHEMES}')
        if self.slot_max_index <= 1:
            raise ValueError('slot_max_index must be greater than 1')
        if self.slot_pe_dim <= 0 or self.slot_pe_dim % 2 != 0:
            raise ValueError('slot_pe_dim must be a positive even number')
