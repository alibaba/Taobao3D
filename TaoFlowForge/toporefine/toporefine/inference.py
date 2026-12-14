"""Standalone vertex refinement with released inference-only weights."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import load_file

from .checkpoint import checkpoint_config, verify_checkpoint
from .config import ModelConfig
from .io import cell_centers, load_input, restore_points, stage2_vertices, write_ply
from .model import RefinementModel
from .queries import layout_from_counts


def decode_prefix(logits):
    if logits.ndim != 3 or logits.shape[-1] != 128 or not torch.isfinite(logits).all():
        raise ValueError('Expected finite [B, P, 128] existence logits.')
    scores = torch.cat((logits.new_zeros(*logits.shape[:2], 1).float(), logits.float().cumsum(-1)), -1)
    return scores.argmax(-1)


def load_model(checkpoint_dir, device, verify_checksum=True, query_chunk_size=None):
    checkpoint_dir = Path(checkpoint_dir)
    config = checkpoint_config(checkpoint_dir)
    verify_checkpoint(checkpoint_dir, checksum=verify_checksum)
    weights = checkpoint_dir / config['weights']
    architecture = dict(config['model_config'])
    if query_chunk_size is not None:
        if query_chunk_size <= 0:
            raise ValueError('query_chunk_size must be positive.')
        architecture['query_chunk_size'] = query_chunk_size
    model = RefinementModel(ModelConfig(**architecture), config['prefix_decoder'])
    model.load_state_dict(load_file(str(weights), device='cpu'), strict=True)
    return model.eval().requires_grad_(False).to(device), config


@torch.inference_mode()
def refine(model, cells, device, precision='auto', max_output_queries=100000, max_input_points=24000):
    if max_output_queries < 1 or max_input_points < 1:
        raise ValueError('Input and output budgets must be positive.')
    if len(cells) > max_input_points:
        raise ValueError(f'{len(cells)} unique input cells exceed the input budget {max_input_points}.')
    parent = cells // 8
    ids, input_counts = np.unique(parent[:, 0] * 4096 + parent[:, 1] * 64 + parent[:, 2], return_counts=True)
    points = torch.from_numpy(cell_centers(cells))[None].to(device)
    mask = torch.ones(points.shape[:2], dtype=torch.bool, device=device)
    queries = torch.from_numpy(ids.astype(np.int64))[None].to(device)
    if precision == 'auto':
        precision = 'bf16' if device.type == 'cuda' and torch.cuda.is_bf16_supported() else 'fp32'
    if precision == 'bf16' and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('BF16 requires a CUDA device with BF16 support; choose --precision fp32.')
    if precision not in ('bf16', 'fp32'):
        raise ValueError('Unknown precision.')
    context = torch.autocast('cuda', dtype=torch.bfloat16) if precision == 'bf16' else nullcontext()
    start = time.perf_counter()
    with context:
        latent = model.ae.encoder(points, mask)
        logits = model.prefix_decoder(latent, queries).float()
        counts = decode_prefix(logits)
        total = int(counts.sum())
        if total > max_output_queries:
            raise ValueError(f'Predicted {total} vertices exceed the output budget {max_output_queries}.')
        if total:
            layout = layout_from_counts(queries, counts)
            vertices = model.ae.vertex_decoder(latent, layout)['points'][0][layout.mask[0]].float().cpu().numpy()
        else:
            vertices = np.empty((0, 3), dtype=np.float32)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    if not np.isfinite(vertices).all():
        raise FloatingPointError('Coordinate decoder returned nonfinite vertices.')
    return vertices, {'input_unique_cells': len(cells), 'input_max_parent_count': int(input_counts.max()),
                      'parent_ids': ids.tolist(), 'input_counts': input_counts.tolist(),
                      'predicted_counts': counts[0].cpu().tolist(), 'output_vertices': total,
                      'precision': precision, 'seconds': time.perf_counter() - start,
                      'existence_logits': logits[0].cpu().tolist()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--checkpoint-dir', default='checkpoints')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--input-frame', choices=['auto', 'normalized', 'world'], default='auto')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--precision', choices=['auto', 'bf16', 'fp32'], default='auto')
    parser.add_argument('--max-input-points', type=int, default=24000)
    parser.add_argument('--max-output-queries', type=int, default=100000)
    parser.add_argument('--query-chunk-size', type=int)
    parser.add_argument('--stage2-resolution', type=int, default=512)
    parser.add_argument('--skip-checksum', action='store_true', help='Skip the local weight integrity check.')
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda'):
        parser.error('Supported devices are cpu and cuda[:index].')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            parser.error('CUDA is unavailable; use --device cpu.')
        if device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        torch.cuda.set_device(device)
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        parser.error('Use an empty or new output directory.')
    cells, transform = load_input(args.input, args.input_frame)
    model, config = load_model(args.checkpoint_dir, device, not args.skip_checksum, args.query_chunk_size)
    vertices, metadata = refine(model, cells, device, args.precision, args.max_output_queries, args.max_input_points)
    handoff, handoff_cells, handoff_stats = stage2_vertices(vertices, args.stage2_resolution)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / 'refined_vertices.npy', vertices)
    write_ply(output / 'refined_vertices.ply', vertices)
    np.save(output / 'stage2_vertices.npy', handoff)
    np.save(output / 'stage2_cells.npy', handoff_cells)
    write_ply(output / 'stage2_vertices.ply', handoff)
    if transform is not None:
        np.save(output / 'refined_vertices_world.npy', restore_points(vertices, transform))
    metadata.update(status='success' if len(vertices) else 'empty_prediction',
                    normalization=transform, stage2=handoff_stats)
    (output / 'prediction.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({'output_dir': str(output.resolve()), 'status': metadata['status'],
                      'refined_vertices': len(vertices), 'stage2_vertices': len(handoff)}))


if __name__ == '__main__':
    main()
