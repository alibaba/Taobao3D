"""Reconstruct oriented faces with the bundled connectivity model."""
import argparse
import json
import math
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vertices', required=True, help='stage2_vertices.npy from infer.py')
    parser.add_argument('--checkpoint', default='checkpoints/connectivity/stage2.pt', help='Connectivity checkpoint path')
    parser.add_argument('--dino-path', '--dino-checkpoint', dest='dino_path', default='checkpoints/dinov3-large', help='Local Hugging Face DINOv3 directory (default: %(default)s), if not embedded in stage2.pt')
    parser.add_argument('--image', required=True, help='The aligned RGB conditioning image used for this asset')
    parser.add_argument('--output', required=True)
    parser.add_argument('--prediction-json', help='Restore original coordinates using stage-1 normalization metadata')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--cfg-scale', type=float, default=3.0)
    parser.add_argument('--t-shift', type=float, default=1.0)
    parser.add_argument('--edge-threshold', type=float, default=.5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        parser.error('Output already exists; choose a new filename.')
    for name in ('vertices', 'image', 'checkpoint', 'prediction_json'):
        value = getattr(args, name)
        if value and not Path(value).is_file():
            parser.error(f'{name} file does not exist: {value}')
    if not 0 <= args.seed < 2 ** 32:
        parser.error('Seed must lie in [0, 2**32).')
    if (args.steps < 1 or not 0 < args.edge_threshold < 1 or
            not math.isfinite(args.t_shift) or args.t_shift <= 0 or not math.isfinite(args.cfg_scale)):
        parser.error('Use positive steps/time shift and an edge threshold between 0 and 1.')

    import numpy as np
    import torch
    from .io import restore_points, stage2_vertices, validate_points
    from .topology.image import prepare_image, seed_all
    from .topology.stage2 import load_stage2_model

    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        parser.error('Connectivity reconstruction requires CUDA.')
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    torch.cuda.set_device(device)
    resolution = 512
    original = validate_points(np.load(args.vertices, allow_pickle=False))
    vertices, _, _ = stage2_vertices(original, resolution)
    if not len(vertices):
        parser.error('No in-bounds vertices remain for connectivity reconstruction.')
    dino_path = str(Path(args.dino_path).expanduser().resolve()) if args.dino_path else None
    model = load_stage2_model(args.checkpoint, device, dino_checkpoint_path=dino_path)
    image_tensor = prepare_image(args.image, size=1024)
    # Loading may consume RNG; seed only after the model and image are prepared.
    seed_all(args.seed)
    with torch.inference_mode():
        mesh = model.infer(
            image_tensor, vertices,
            voxel_resolution=resolution, num_steps=args.steps, cfg_scale=args.cfg_scale,
            edge_threshold=args.edge_threshold, time_shift=args.t_shift)
    if mesh is None or not len(mesh.faces):
        raise RuntimeError('The connectivity backend returned no faces.')
    if args.prediction_json:
        metadata = json.loads(Path(args.prediction_json).read_text())
        transform = metadata.get('normalization')
        if transform is not None:
            mesh.vertices = restore_points(mesh.vertices, transform)
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output))
    print(f'Saved mesh: {output.resolve()} ({len(mesh.vertices)} vertices, {len(mesh.faces)} faces)')


if __name__ == '__main__':
    main()
