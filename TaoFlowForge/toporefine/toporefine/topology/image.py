# Reference: alibaba/Taobao3D, TaoFlowForge/taoflowforge/image.py and random.py
# Revision: 0fd317733cb719a40514565b524f96bfb4db338d (Apache-2.0).
# Local implementation: foreground image preparation and sampling seeds only.
"""Local image preparation; no background-removal or vertex-generation models."""
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch


def prepare_image(path, size=1024):
    with Image.open(Path(path)) as source:
        rgba = source.convert('RGBA')
        white = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(white, rgba).convert('RGB')
    side = max(rgb.size)
    canvas = Image.new('RGB', (side, side), (255, 255, 255))
    canvas.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
    resized = canvas.resize((size, size), Image.Resampling.LANCZOS)
    array = np.asarray(resized, dtype=np.float32) / np.float32(255)
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
