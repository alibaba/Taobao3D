# Reference: alibaba/Taobao3D, TaoFlowForge/taoflowforge/models/dino.py
# Revision: 0fd317733cb719a40514565b524f96bfb4db338d (Apache-2.0).
# Local implementation: checkpoint-compatible DINOv3 wrapper and tensor preprocessing.
# No vertex-generation code or torchvision preprocessing is imported.
"""Image conditioning with the parameter layout expected by stage2.pt."""
import torch
from torch import nn
from torch.nn import functional as F


class DinoConditioner(nn.Module):
    hidden_size = 1024
    num_register_tokens = 4

    def __init__(self, image_size=1024):
        super().__init__()
        from transformers import DINOv3ViTConfig, DINOv3ViTModel
        architecture = dict(
            patch_size=16, hidden_size=1024, intermediate_size=4096,
            num_hidden_layers=24, num_attention_heads=16, hidden_act='gelu',
            attention_dropout=0.0, initializer_range=0.02, layer_norm_eps=1e-5,
            rope_theta=100.0, image_size=224, num_channels=3, query_bias=True,
            key_bias=False, value_bias=True, proj_bias=True, mlp_bias=True,
            layerscale_value=1.0, drop_path_rate=0.0, use_gated_mlp=False,
            num_register_tokens=4, pos_embed_shift=None, pos_embed_jitter=None,
            pos_embed_rescale=2.0, apply_layernorm=True,
        )
        self.model = DINOv3ViTModel(DINOv3ViTConfig(**architecture))
        self.image_size = int(image_size)
        self.num_patches = (self.image_size // 16) ** 2
        self.model.eval().requires_grad_(False)

    def materialize_nonpersistent_buffers(self):
        rope = self.model.rope_embeddings
        if rope.inv_freq.is_meta:
            indices = torch.arange(0, 1, 4 / rope.head_dim, dtype=torch.float32)
            rope.inv_freq = torch.pow(rope.base, indices).reciprocal().to(dtype=rope.inv_freq.dtype)

    def forward(self, image):
        parameter = next(self.model.parameters())
        image = image.to(device=parameter.device, dtype=parameter.dtype)
        height, width = image.shape[-2:]
        size = self.image_size
        if min(height, width) != size:
            resized = (size, int(size * width / height)) if height <= width else (int(size * height / width), size)
            image = F.interpolate(image, size=resized, mode='bilinear', align_corners=False, antialias=True)
        height, width = image.shape[-2:]
        top, left = int(round((height - size) / 2)), int(round((width - size) / 2))
        image = image[..., top:top + size, left:left + size]
        mean = image.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = image.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        output = self.model((image - mean) / std).last_hidden_state
        return output[:, 1 + self.num_register_tokens:, :]


def load_pretrained_dino_state_dict(pretrained_path):
    from transformers import DINOv3ViTModel
    model = DINOv3ViTModel.from_pretrained(str(pretrained_path), local_files_only=True)
    return {'model.' + name: tensor for name, tensor in model.state_dict().items()}
