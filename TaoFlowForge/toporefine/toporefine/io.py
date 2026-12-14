"""Input geometry, GT512 cells, and the connectivity-stage handoff."""
from pathlib import Path
import numpy as np


def validate_points(points):
    points = np.asarray(points)
    if points.dtype.kind not in 'fiu' or points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError('Expected a nonempty real-valued [N, 3] vertex array.')
    points = points.astype(np.float32)
    if not np.isfinite(points).all():
        raise ValueError('Vertices must be finite.')
    return points


def canonical_cells(cells):
    cells = np.asarray(cells)
    if cells.ndim != 2 or cells.shape[1] != 3 or not len(cells) or cells.dtype.kind not in 'iu':
        raise ValueError('fine_coords must be a nonempty integer [N, 3] array.')
    if (cells < 0).any() or (cells > 511).any():
        raise ValueError('fine_coords must be in [0, 511].')
    return np.unique(cells.astype(np.int32), axis=0)


def cells_from_points(points):
    points = validate_points(points)
    if ((points < -1) | (points > 1)).any():
        raise ValueError('Normalized input vertices must be in [-1, 1]. Use --input-frame world to normalize.')
    return canonical_cells(np.minimum(np.floor((points + np.float32(1)) * np.float32(256)), 511).astype(np.int32))


def cell_centers(cells):
    return -1 + (cells.astype(np.float32) + np.float32(.5)) / np.float32(256)


def normalize_points(points):
    points = validate_points(points)
    lo, hi = points.min(0), points.max(0)
    center = (lo + hi) * np.float32(.5)
    extent = np.max(hi - lo)
    if extent <= 0:
        raise ValueError('Cannot normalize geometry with zero bounding-box extent.')
    scale = np.float32(1.92) / max(extent, np.float32(1e-8))
    normalized = (points - center) * scale
    return normalized, {'center': center.tolist(), 'scale': float(scale), 'padding_fraction': .02}


def load_input(path, frame='auto'):
    path = Path(path)
    if frame not in ('auto', 'normalized', 'world'):
        raise ValueError('Unknown input coordinate frame.')
    transform = None
    suffix = path.suffix.lower()
    if suffix == '.npz':
        with np.load(path, allow_pickle=False) as archive:
            if 'fine_coords' in archive:
                if frame == 'world':
                    raise ValueError('fine_coords are already normalized; use --input-frame normalized or auto.')
                return canonical_cells(archive['fine_coords']), None
            if 'points' not in archive:
                raise ValueError('NPZ requires fine_coords or points.')
            points = validate_points(archive['points'])
        if frame == 'auto':
            frame = 'normalized'
    elif suffix == '.npy':
        points = validate_points(np.load(path, allow_pickle=False))
        if frame == 'auto':
            frame = 'normalized'
    elif suffix in ('.obj', '.ply', '.glb', '.gltf', '.stl', '.off'):
        import trimesh
        geometry = trimesh.load(str(path), process=False)
        if isinstance(geometry, trimesh.Scene):
            chunks = []
            for node in geometry.graph.nodes_geometry:
                matrix, name = geometry.graph[node]
                item = geometry.geometry[name]
                if hasattr(item, 'vertices'):
                    chunks.append(trimesh.transform_points(item.vertices, matrix))
            if not chunks:
                raise ValueError('Scene contains no vertices.')
            points = validate_points(np.concatenate(chunks))
        else:
            points = validate_points(geometry.vertices)
        if frame == 'auto':
            frame = 'world'
    else:
        raise ValueError(f'Unsupported input format: {suffix}')
    if frame == 'world':
        points, transform = normalize_points(points)
    return cells_from_points(points), transform


def restore_points(points, transform):
    if transform is None:
        return np.asarray(points, dtype=np.float32)
    return np.asarray(points, dtype=np.float32) / np.float32(transform['scale']) + np.asarray(transform['center'], dtype=np.float32)


def stage2_vertices(points, resolution=512):
    """Endpoint lattice q/(R-1)*2-1; do not normalize the refined bbox again."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Invalid refined vertices.')
    if resolution < 2:
        raise ValueError('Stage-2 resolution must be at least 2.')
    in_bounds = ((points >= -1) & (points <= 1)).all(1)
    cells = np.rint((points[in_bounds].astype(np.float64) + 1) * .5 * (resolution - 1)).astype(np.int64)
    cells = np.unique(cells, axis=0)
    if len(cells):
        cells = cells[np.lexsort((cells[:, 1], cells[:, 0], cells[:, 2]))]
    vertices = (cells.astype(np.float64) / (resolution - 1) * 2 - 1).astype(np.float32)
    stats = {'resolution': resolution, 'out_of_bounds_dropped': int((~in_bounds).sum()),
             'duplicate_cells_merged': int(in_bounds.sum()) - len(cells), 'vertices': len(cells)}
    return vertices, cells, stats


def write_ply(path, points):
    points = np.asarray(points, dtype=np.float32)
    with Path(path).open('w') as output:
        output.write(f'ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
        np.savetxt(output, points, fmt='%.9g')
