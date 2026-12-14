from __future__ import annotations
from typing import Any, Dict, Optional
import torch
from torch import nn
from .attention import ResidualCrossAttentionBlock, Transformer
from .config import ModelConfig
from .embeddings import FourierEmbedder
from .slot_encoders import SlotEncoder
from .queries import VoxelQueryLayout

class EncoderStage(nn.Module):
    """Hunyuan-style stage: repeated vertex reads followed by latent processing."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.cross_blocks = nn.ModuleList([ResidualCrossAttentionBlock(width=config.width,
            heads=config.heads,
            qkv_bias=config.qkv_bias,
            qk_norm=config.qk_norm) for _ in range(config.encoder_cross_layers_per_stage)])
        self.self_blocks = Transformer(width=config.width,
            layers=config.encoder_self_layers_per_stage,
            heads=config.heads,
            qkv_bias=config.qkv_bias,
            qk_norm=config.qk_norm)

    def forward(self,
        latents: torch.Tensor,
        vertex_tokens: torch.Tensor,
        vertex_mask: torch.Tensor) -> torch.Tensor:
        for block in self.cross_blocks:
            latents = block(latents, vertex_tokens, vertex_mask)
        return self.self_blocks(latents)

class LearnedLatentVertexEncoder(nn.Module):
    """Encode a variable-sized vertex set into fixed learned latent tokens."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.vertex_embedder = FourierEmbedder(input_dim=3,
            num_freqs=config.num_freqs,
            include_input=True,
            include_pi=config.include_pi)
        self.input_proj = nn.Linear(self.vertex_embedder.out_dim, config.width)
        self.learned_latents = nn.Parameter(torch.empty(1, config.num_latents, config.width))
        nn.init.normal_(self.learned_latents, std=0.02)
        self.stages = nn.ModuleList([EncoderStage(config) for _ in range(config.encoder_num_stages)])
        self.output_norm = nn.LayerNorm(config.width)

    def forward(self, vertices: torch.Tensor, vertex_mask: torch.Tensor) -> torch.Tensor:
        if vertices.ndim != 3 or vertices.shape[-1] != 3:
            raise ValueError('vertices must have shape [B, N, 3]')
        if vertex_mask.shape != vertices.shape[:2] or vertex_mask.dtype != torch.bool:
            raise ValueError('vertex_mask must be boolean with shape [B, N]')
        vertex_tokens = self.input_proj(self.vertex_embedder(vertices))
        vertex_tokens = vertex_tokens.masked_fill(~vertex_mask[..., None], 0.0)
        latents = self.learned_latents.expand(vertices.shape[0], -1, -1)
        for stage in self.stages:
            latents = stage(latents, vertex_tokens, vertex_mask)
        return self.output_norm(latents)

class VoxelVertexDecoder(nn.Module):
    """Decode one vertex offset for every center+slot voxel query."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.center_embedder = FourierEmbedder(input_dim=3,
            num_freqs=config.num_freqs,
            include_input=True,
            include_pi=config.include_pi)
        self.slot_embedder = SlotEncoder(scheme=config.slot_encoding,
            max_index=config.slot_max_index,
            pe_dim=config.slot_pe_dim,
            denominator=config.slot_denominator,
            num_freqs=config.slot_num_freqs,
            include_pi=config.include_pi)
        self.center_proj = nn.Linear(self.center_embedder.out_dim, config.width)
        self.slot_proj = nn.Linear(self.slot_embedder.out_dim, config.width)
        self.cross_attention_blocks = nn.ModuleList([ResidualCrossAttentionBlock(width=config.width,
            heads=config.heads,
            qkv_bias=config.qkv_bias,
            qk_norm=config.qk_norm) for _ in range(config.decoder_cross_layers)])
        self.output_norm = nn.LayerNorm(config.width)
        offset_layers = []
        for _ in range(config.offset_head_layers - 1):
            offset_layers.extend([nn.Linear(config.width, config.width), nn.GELU()])
        offset_layers.append(nn.Linear(config.width, 3))
        self.offset_head = nn.Sequential(*offset_layers)
        voxel_size = (torch.tensor(config.bounds_max,
            dtype=torch.float32) - torch.tensor(config.bounds_min,
            dtype=torch.float32)) / config.voxel_resolution
        self.register_buffer('voxel_size', voxel_size, persistent=True)

    def forward(self, latents: torch.Tensor, layout: VoxelQueryLayout) -> Dict[str, torch.Tensor]:
        query = self.center_proj(self.center_embedder(layout.centers))
        query = query + self.slot_proj(self.slot_embedder(layout.slot_rank,
            layout.points_per_voxel,
            layout.slot_positions))
        query = query.masked_fill(~layout.mask[..., None], 0.0)
        decoded_chunks = []
        for start in range(0, query.shape[1], self.config.query_chunk_size):
            decoded = query[:, start:start + self.config.query_chunk_size]
            for block in self.cross_attention_blocks:
                decoded = block(decoded, latents)
            decoded_chunks.append(decoded)
        decoded = torch.cat(decoded_chunks, dim=1)
        normalized_offsets = self.offset_head(self.output_norm(decoded))
        points = layout.centers + normalized_offsets * self.voxel_size.to(dtype=normalized_offsets.dtype)
        normalized_offsets = normalized_offsets.masked_fill(~layout.mask[..., None], 0.0)
        points = points.masked_fill(~layout.mask[..., None], 0.0)
        return {'points': points,
            'normalized_offsets': normalized_offsets,
            'point_mask': layout.mask,
            'voxel_centers': layout.centers,
            'voxel_indices': layout.voxel_indices,
            'slot_positions': layout.slot_positions,
            'slot_rank': layout.slot_rank,
            'points_per_voxel': layout.points_per_voxel}

class VertexAutoencoder(nn.Module):

    def __init__(self, config: Optional[ModelConfig]=None, **config_kwargs) -> None:
        super().__init__()
        if config is not None and config_kwargs:
            raise ValueError('pass either a ModelConfig or keyword configuration, not both')
        self.config = config if config is not None else ModelConfig(**config_kwargs)
        self.encoder = LearnedLatentVertexEncoder(self.config)
        self.vertex_decoder = VoxelVertexDecoder(self.config)

    def encode(self, vertices: torch.Tensor, vertex_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(vertices, vertex_mask)
