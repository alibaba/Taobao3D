# Reference: alibaba/Taobao3D, TaoFlowForge/taoflowforge/models/flow.py
# Revision: 0fd317733cb719a40514565b524f96bfb4db338d (Apache-2.0).
# Local implementation: velocity-only Euler integration for connectivity inference.
"""Euler integration and classifier-free guidance for topology latents."""
import math
import numpy as np
import torch


class EulerFlowSampler:
    def __init__(self, prediction_type='velocity'):
        if prediction_type != 'velocity':
            raise ValueError('The connectivity checkpoint predicts flow velocity.')

    @torch.no_grad()
    def sample(self, model, shape, *, num_steps, device, dtype, model_kwargs,
               cfg_scale=1.0, unconditional_kwargs=None, time_shift=1.0,
               initial_state=None, show_progress=True, description='Topology sampling'):
        if num_steps < 1 or not math.isfinite(time_shift) or time_shift <= 0:
            raise ValueError('Use positive steps and a finite positive time shift.')
        if not math.isfinite(cfg_scale):
            raise ValueError('CFG scale must be finite.')
        shape = tuple(shape)
        if not shape or min(shape) < 1:
            raise ValueError('Sample dimensions must be positive.')
        if initial_state is None:
            state = torch.randn(*shape, device=device, dtype=dtype)
        else:
            if tuple(initial_state.shape) != shape:
                raise ValueError('Initial topology noise has the wrong shape.')
            state = initial_state.to(device=device, dtype=dtype)
        grid = np.linspace(0.0, 1.0, num_steps + 1)
        if time_shift != 1.0:
            grid = grid / np.maximum(grid + time_shift * (1.0 - grid), 1e-8)
            grid[0], grid[-1] = 0.0, 1.0
        indices = range(num_steps)
        if show_progress:
            from tqdm.auto import tqdm
            indices = tqdm(indices, desc=description, leave=False, unit='step')
        for index in indices:
            time = torch.full((shape[0],), grid[index], device=device, dtype=dtype)
            velocity = model(state, time, **model_kwargs)
            if cfg_scale != 1.0 and unconditional_kwargs is not None:
                unconditioned = model(state, time, **unconditional_kwargs)
                velocity = unconditioned + cfg_scale * (velocity - unconditioned)
            state = state + velocity * (grid[index + 1] - grid[index])
        return state
