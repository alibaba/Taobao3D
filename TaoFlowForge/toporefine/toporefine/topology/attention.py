# Reference: alibaba/Taobao3D, TaoFlowForge/taoflowforge/models/attention.py
# Revision: 0fd317733cb719a40514565b524f96bfb4db338d (Apache-2.0).
# Local implementation: PyTorch SDPA only; no first-stage or FlashAttention imports.
"""Attention operations for the bundled connectivity DiT."""
import torch
from torch.nn import functional as F


def _attention(query, key, value, valid_keys=None):
    if query.ndim != 4 or key.ndim != 4 or value.shape != key.shape:
        raise ValueError('Attention expects [batch, heads, tokens, channels] tensors.')
    mask = None
    if valid_keys is not None:
        valid_keys = valid_keys.to(device=query.device, dtype=torch.bool)
        if tuple(valid_keys.shape) != (query.shape[0], key.shape[2]):
            raise ValueError('Key validity mask does not match the attention sequence.')
        if not bool(valid_keys.any(-1).all()):
            raise ValueError('Each sample needs at least one valid key.')
        mask = valid_keys[:, None, None, :]
    # Match the release's CUDA attention compute precision. CPU tests use the
    # incoming dtype, without forcing a CUDA-only attention kernel.
    dtype = torch.bfloat16 if query.device.type == 'cuda' else query.dtype
    result = F.scaled_dot_product_attention(
        query.to(dtype), key.to(dtype), value.to(dtype), attn_mask=mask,
        dropout_p=0.0, is_causal=False,
    )
    return result.to(query.dtype)


def flash_attn_qkv(query, key, value):
    """Checkpoint-compatible call signature backed by PyTorch SDPA."""
    return _attention(query, key, value)


def flash_attn_varlen_qkv(query, key, value, valid_mask):
    return _attention(query, key, value, valid_mask)


def flash_attn_varlen_cross_qkv(query, key, value, valid_key_mask):
    return _attention(query, key, value, valid_key_mask)
