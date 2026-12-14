"""Complete mesh refinement using separate local inference processes."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Flawed mesh (OBJ/PLY/GLB/GLTF/STL/OFF)')
    parser.add_argument('--image', required=True, help='Aligned reference image')
    parser.add_argument('--checkpoint-dir', default='checkpoints')
    parser.add_argument('--connectivity-checkpoint', default='checkpoints/connectivity/stage2.pt')
    parser.add_argument('--dino-checkpoint', default='checkpoints/dinov3-large', help='Matching local DINOv3 directory (default: %(default)s), if required by the connectivity checkpoint')
    parser.add_argument('--output-dir', required=True, help='New or empty directory; final output is refined_mesh.obj')
    parser.add_argument('--input-frame', choices=('world', 'normalized'), default='world')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precision', choices=('auto', 'bf16', 'fp32'), default='auto')
    parser.add_argument('--max-input-points', type=int, default=24000)
    parser.add_argument('--max-output-queries', type=int, default=100000)
    parser.add_argument('--query-chunk-size', type=int)
    parser.add_argument('--skip-checksum', action='store_true')
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--cfg-scale', type=float, default=3.0)
    parser.add_argument('--t-shift', type=float, default=1.0)
    parser.add_argument('--edge-threshold', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=42)
    return parser


def _preflight(args):
    source = Path(args.input).expanduser().resolve()
    image = Path(args.image).expanduser().resolve()
    checkpoint = Path(args.connectivity_checkpoint).expanduser().resolve()
    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    if source.suffix.lower() not in ('.obj', '.ply', '.glb', '.gltf', '.stl', '.off'):
        raise ValueError('--input must be a mesh; use infer.py directly for NPY/NPZ vertices.')
    for path in (source, image, checkpoint, checkpoint_dir / 'config.json'):
        if not path.is_file():
            raise ValueError(f'Required input/checkpoint file not found: {path}')
    config = json.loads((checkpoint_dir / 'config.json').read_text())
    filename = config['weights']
    if Path(filename).name != filename or not (checkpoint_dir / filename).is_file():
        raise ValueError('Vertex checkpoint manifest does not name an available local weight file.')
    if args.dino_checkpoint and not Path(args.dino_checkpoint).expanduser().is_dir():
        raise ValueError('--dino-checkpoint must be a local pretrained directory.')
    if args.device != 'cuda' and not (args.device.startswith('cuda:') and args.device[5:].isdigit()):
        raise ValueError('The complete mesh pipeline requires a CUDA device.')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError('Use a new or empty output directory.')
    if args.max_input_points < 1 or args.max_output_queries < 1 or (args.query_chunk_size is not None and args.query_chunk_size < 1):
        raise ValueError('Input, output and query chunk budgets must be positive.')
    if (args.steps < 1 or not math.isfinite(args.cfg_scale) or
            not math.isfinite(args.t_shift) or args.t_shift <= 0 or
            not 0 < args.edge_threshold < 1 or not 0 <= args.seed < 2 ** 32):
        raise ValueError('Invalid connectivity sampling parameters.')
    return source, image, checkpoint, checkpoint_dir, output


def run_pipeline(args, runner=subprocess.run):
    source, image, checkpoint, checkpoint_dir, output = _preflight(args)
    intermediate = output / 'vertices'
    final_mesh = output / 'refined_mesh.obj'
    first = [sys.executable, '-m', 'toporefine.inference', '--input', str(source),
             '--checkpoint-dir', str(checkpoint_dir), '--output-dir', str(intermediate),
             '--input-frame', args.input_frame, '--device', args.device,
             '--precision', args.precision, '--max-input-points', str(args.max_input_points),
             '--max-output-queries', str(args.max_output_queries), '--stage2-resolution', '512']
    if args.query_chunk_size is not None:
        first += ['--query-chunk-size', str(args.query_chunk_size)]
    if args.skip_checksum:
        first += ['--skip-checksum']
    second = [sys.executable, '-m', 'toporefine.connectivity', '--checkpoint', str(checkpoint),
              '--vertices', str(intermediate / 'stage2_vertices.npy'), '--image', str(image),
              '--prediction-json', str(intermediate / 'prediction.json'),
              '--output', str(final_mesh),
              '--device', args.device, '--steps', str(args.steps), '--cfg-scale', str(args.cfg_scale),
              '--t-shift', str(args.t_shift), '--edge-threshold', str(args.edge_threshold),
              '--seed', str(args.seed)]
    if args.dino_checkpoint:
        second += ['--dino-checkpoint', str(Path(args.dino_checkpoint).expanduser().resolve())]
    output.mkdir(parents=True, exist_ok=True)
    # A completed process releases its model/GPU allocations before the next
    # stage loads its weights, so both large models need not fit at once.
    runner(first, check=True, cwd=ROOT)
    prediction = json.loads((intermediate / 'prediction.json').read_text())
    if prediction.get('status') != 'success' or prediction.get('stage2', {}).get('vertices', 0) < 1:
        raise RuntimeError('Vertex refinement produced no vertices for connectivity reconstruction.')
    runner(second, check=True, cwd=ROOT)
    if not final_mesh.is_file():
        raise RuntimeError('Connectivity reconstruction did not produce a mesh.')
    with final_mesh.open() as mesh_file:
        has_faces = any(line.split(maxsplit=1)[:1] == ['f'] for line in mesh_file)
    if not has_faces:
        raise RuntimeError('Connectivity reconstruction did not produce a nonempty mesh.')
    return final_mesh


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        final_mesh = run_pipeline(args)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')
    print(f'Saved refined mesh: {final_mesh}')
    return 0
