"""Parallel reconstruction via precomputed affine scan weights.

Implements Eqs. (6)-(8) of "Parallelizing Flows for One-Pass Action Generation":
given aligned candidates C_i and batched velocity predictions V_i under the
latest observation, extrapolates denoised endpoints D_i = C_i +/- r_i V_i and
reconstructs all updated chunks in parallel via one matrix product:

    X_i' = b_i C_0 + sum_{j=0}^{i-1} M_{ij} D_j,   i = 1, ..., N,

where b_i = r_i / r_0 and M is lower-triangular with convex row weights
satisfying b_i + sum_j M_{ij} = 1.
"""

import torch

from oneflow_policy.core.alignment import accumulation_dtype


class AffineScan:
    """Closed-form parallel reconstruction operator for a fixed denoising grid.

    For a strictly descending remaining-noise grid ``r_0 > r_1 > ... > r_N = 0``,
    ``alpha_i = r_{i+1} / r_i`` and ``1 - alpha_i = (r_i - r_{i+1}) / r_i``.
    Because ``r_N = 0``, the final row has ``alpha_{N-1} = 0`` and produces
    ``X_N' = D_{N-1}`` directly.
    """

    def __init__(self, remaining, *, dtype=None):
        self.dtype = dtype
        grid = torch.as_tensor(remaining, dtype=torch.float64).detach().cpu().clone()
        if (
            grid.ndim != 1
            or len(grid) < 2
            or not torch.isfinite(grid).all()
            or grid[-1] != 0
            or (grid[:-1] <= grid[1:]).any()
        ):
            raise ValueError("Remaining-time grid must strictly decrease to zero")
        self.remaining = grid
        count = len(grid) - 1
        alpha = grid[1:] / grid[:-1]
        self.matrix = torch.zeros(count, count, dtype=torch.float64)
        for i in range(count):
            if i:
                self.matrix[i] = alpha[i] * self.matrix[i - 1]
            self.matrix[i, i] = 1 - alpha[i]
        self.boundary = grid[1:] / grid[0]
        self._cache = {}

    def tensors(self, reference):
        key = (reference.device, accumulation_dtype(reference, self.dtype))
        if key not in self._cache:
            self._cache[key] = tuple(
                x.to(device=key[0], dtype=key[1])
                for x in (self.remaining, self.matrix, self.boundary)
            )
        return self._cache[key]

    def __call__(self, candidates, velocities, velocity_sign=1):
        if candidates.shape[0] != len(self.remaining) or velocities.shape != candidates[:-1].shape:
            raise ValueError("Candidate/velocity shapes disagree with the scan grid")
        remaining, matrix, boundary = self.tensors(candidates)
        dtype = matrix.dtype
        # Honor the explicit trajectory dtype independently of surrounding autocast.
        with torch.autocast(device_type=candidates.device.type, enabled=False):
            shape = (-1,) + (1,) * (candidates.ndim - 1)
            endpoints = candidates[:-1].to(dtype) + velocity_sign * remaining[:-1].reshape(
                shape
            ) * velocities.to(dtype)
            updated = (matrix @ endpoints.flatten(1)).reshape_as(endpoints)
            updated = updated + boundary.reshape(shape) * candidates[0].to(dtype)
            return torch.cat((candidates[:1].to(dtype), updated))


def euler_prefix(noise, velocities, *, sigmas=None, remaining=None, velocity_sign=1, dtype=None):
    """Cumulative Euler prefix sum (comparison update in Appendix C.6).

    Supports both uniform and non-uniform ascending or descending grids while
    preserving ``accumulation_dtype(noise, dtype)`` precision.
    """
    acc_dtype = accumulation_dtype(noise, dtype)
    first = noise.to(acc_dtype).unsqueeze(0)
    if sigmas is not None:
        grid = torch.as_tensor(sigmas, device=velocities.device, dtype=acc_dtype)
        if grid.ndim != 1 or len(grid) != len(velocities) + 1:
            raise ValueError("Sigma grid and velocity count disagree")
        dt = grid[1:] - grid[:-1]
    elif remaining is not None:
        grid = torch.as_tensor(remaining, device=velocities.device, dtype=acc_dtype)
        if grid.ndim != 1 or len(grid) != len(velocities) + 1:
            raise ValueError("Remaining grid and velocity count disagree")
        dt = velocity_sign * (grid[:-1] - grid[1:])
    else:
        dt = torch.full(
            (velocities.shape[0],),
            float(velocity_sign) / velocities.shape[0],
            device=velocities.device,
            dtype=acc_dtype,
        )
    dt = dt.reshape(-1, *([1] * (velocities.ndim - 1)))
    increments = velocities.to(acc_dtype) * dt
    return torch.cat((first, first + increments.cumsum(0)))
