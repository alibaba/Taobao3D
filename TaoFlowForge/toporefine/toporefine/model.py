from __future__ import annotations
import torch
from torch import nn
from .autoencoder import VertexAutoencoder
from .attention import ResidualCrossAttentionBlock
from .embeddings import FourierEmbedder
from .queries import parent_centers

class PrefixDecoder(nn.Module):
    """Read shared latent using one position-only query per candidate parent."""

    def __init__(self, latent_width, width=256, heads=8, layers=2, num_freqs=8, chunk_size=512):
        super().__init__()
        self.chunk_size = chunk_size
        if layers < 1 or chunk_size < 1:
            raise ValueError('Positive count layers/chunk required')
        self.position = FourierEmbedder(input_dim=3,
            num_freqs=num_freqs,
            include_input=True,
            include_pi=False)
        self.query_proj = nn.Linear(self.position.out_dim, width)
        self.latent_proj = nn.Sequential(nn.LayerNorm(latent_width), nn.Linear(latent_width, width))
        self.blocks = nn.ModuleList([ResidualCrossAttentionBlock(width, heads) for _ in range(layers)])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128))

    def forward(self, z, parent_ids):
        data = self.latent_proj(z)
        outputs = []
        for start in range(0, parent_ids.shape[1], self.chunk_size):
            q = self.query_proj(self.position(parent_centers(parent_ids[:, start:start + self.chunk_size])))
            for block in self.blocks:
                q = block(q, data)
            outputs.append(self.output(q))
        return torch.cat(outputs, 1)

class RefinementModel(nn.Module):
    """Shared vertex encoder with count and coordinate decoders."""

    def __init__(self, model_config, prefix_config):
        super().__init__()
        self.ae = VertexAutoencoder(model_config)
        self.prefix_decoder = PrefixDecoder(model_config.width, **prefix_config)
