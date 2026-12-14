from dataclasses import dataclass
import torch

@dataclass
class VoxelQueryLayout:
    """Position, rank and predicted count for each coordinate query."""
    centers: torch.Tensor
    voxel_indices: torch.Tensor
    slot_positions: torch.Tensor
    slot_rank: torch.Tensor
    local_uvw: torch.Tensor
    points_per_voxel: torch.Tensor
    mask: torch.Tensor

def parent_centers(ids):
    xyz = torch.stack([ids // 4096, ids // 64 % 64, ids % 64], -1).float()
    return -1 + (xyz + 0.5) / 32

def layout_from_counts(ids, counts, mask=None):
    if ids.ndim != 2 or counts.shape != ids.shape or counts.dtype != torch.long:
        raise ValueError('Expected int64 [B,P] counts')
    mask = torch.ones_like(counts, dtype=torch.bool) if mask is None else mask
    if mask.shape != ids.shape or mask.dtype != torch.bool:
        raise ValueError('Bad parent mask')
    if ((ids < 0) | (ids >= 64 ** 3)).any() or ((counts < 0) | (counts > 128)).any():
        raise ValueError('Invalid parents/counts')
    counts = counts.masked_fill(~mask, 0)
    total = counts.sum(1)
    if (total == 0).any():
        raise ValueError('Empty prediction: handle as an empty output')
    (b, n) = (ids.shape[0], int(total.max()))
    device = ids.device
    xyz = torch.zeros(b, n, 3, device=device)
    vox = torch.zeros(b, n, 3, dtype=torch.long, device=device)
    rank = torch.zeros(b, n, dtype=torch.long, device=device)
    ks = torch.zeros_like(rank)
    valid = torch.zeros(b, n, dtype=torch.bool, device=device)
    for i in range(b):
        p = ids[i][mask[i]]
        k = counts[i][mask[i]]
        if len(torch.unique(p)) != len(p):
            raise ValueError('Duplicate parent ids')
        order = torch.argsort(p)
        (p, k) = (p[order], k[order])
        expanded = torch.repeat_interleave(p, k)
        ni = len(expanded)
        xyz[i, :ni] = parent_centers(expanded)
        vox[i, :ni] = torch.stack([expanded // 4096, expanded // 64 % 64, expanded % 64], -1)
        rank[i, :ni] = torch.arange(ni, device=device) - torch.repeat_interleave(k.cumsum(0) - k, k)
        ks[i, :ni] = torch.repeat_interleave(k, k)
        valid[i, :ni] = True
    position = ((rank.float() + 0.5) / ks.clamp_min(1))[..., None] * valid[..., None]
    return VoxelQueryLayout(xyz, vox, position, rank, torch.zeros_like(xyz), ks, valid)
