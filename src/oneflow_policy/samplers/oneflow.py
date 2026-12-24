"""Shared parallel trajectory update and model-agnostic OneFlow sampler (Algorithm 1)."""

import torch

from oneflow_policy.core.alignment import accumulation_dtype, align_trajectory
from oneflow_policy.core.scan import AffineScan, euler_prefix
from oneflow_policy.core.state import ActionState, require_finite, tensor_signature


def update_trajectory(
    scan,
    candidates,
    velocities,
    update="affine",
    *,
    velocity_sign=1,
    sigmas=None,
    check_finite=True,
):
    """Reconstruct updated denoising chunks from aligned candidates and velocities.

    Args:
        scan: ``AffineScan`` instance for the denoising grid.
        candidates: Aligned chunks ``[N + 1, ..., H, d]``.
        velocities: Batched velocity predictions ``[N, ..., H, d]`` at ``candidates[:-1]``.
        update: ``"affine"`` (OneFlow parallel reconstruction, Eqs. 6-8), ``"jacobi"``
            (independent Euler updates, Eq. 9), or ``"euler_prefix"`` (cumulative Euler updates).
        velocity_sign: ``+1`` for ascending time ``t in [0, 1]`` or ``-1`` for descending
            noise schedules ``sigma_0 > ... > sigma_N = 0``.
        sigmas: Optional descending noise schedule tensor for ``euler_prefix``.
        check_finite: Whether to validate finiteness immediately (deferred during CUDA graph capture).
    """
    if check_finite:
        require_finite(candidates, velocities)
    if update == "affine":
        result = scan(candidates, velocities, velocity_sign=velocity_sign)
    elif update == "euler_prefix":
        remaining, _, _ = scan.tensors(candidates)
        if candidates.shape[0] != len(remaining) or velocities.shape != candidates[:-1].shape:
            raise ValueError("Candidate/velocity shapes disagree with the scan grid")
        result = euler_prefix(
            candidates[0],
            velocities,
            sigmas=sigmas,
            remaining=None if sigmas is not None else remaining,
            velocity_sign=velocity_sign,
            dtype=remaining.dtype,
        )
    elif update == "jacobi":
        remaining, _, _ = scan.tensors(candidates)
        if candidates.shape[0] != len(remaining) or velocities.shape != candidates[:-1].shape:
            raise ValueError("Candidate/velocity shapes disagree with the scan grid")
        dt = (remaining[:-1] - remaining[1:]).reshape(-1, *([1] * (candidates.ndim - 1)))
        old = candidates.to(remaining.dtype)
        result = torch.cat((old[:1], old[:-1] + velocity_sign * dt * velocities.to(old.dtype)))
    else:
        raise ValueError(f"Unknown trajectory update {update!r}")
    if check_finite:
        require_finite(result)
    return result


class OneFlowSampler:
    """Model-agnostic rolling-pipeline sampler implementing Algorithm 1 of OneFlow.

    Wraps any pretrained flow-matching velocity network ``velocity_fn(actions, times, obs)``
    for one-pass closed-loop action generation after native sequential initialization.
    Retained trajectory states accumulate in FP32 (or FP64 for FP64 noise), while
    velocity network calls and returned action chunks preserve the caller's floating dtype.

    Args:
        velocity_fn: Callable ``(actions, times, cond) -> velocity`` where ``actions`` has shape
            ``[B, H_pad, d]``, ``times`` has shape ``[B]``, and the returned velocity has the
            exact same shape ``[B, H_pad, d]``.
        steps: Number of denoising intervals ``N``.
        horizon: Active prediction horizon ``H`` (``H <= H_pad``).
        execute_steps: Number of executed actions ``E`` per replanning step. Receding-horizon
            overlap requires ``1 <= E < H``; ``E == H`` is accepted for non-overlapping checks.
        schedule: Optional 1D denoising grid of length ``N + 1``. Defaults to uniform ascending
            time ``[0, 1/N, ..., 1]``. If descending (e.g., ``sigma_0 > ... > sigma_N = 0``),
            automatically uses descending integration ``X_{i+1} = X_i - (sigma_i - sigma_{i+1}) v``.
        update: Parallel reconstruction mode: ``"affine"`` (default), ``"jacobi"``, or
            ``"euler_prefix"``.
        tail_state_init: Streaming alignment tail extension: ``"stage_residual"`` (default)
            or ``"endpoint_bridge"``.
        repeat_cond: Optional callable ``(cond, repeats) -> repeated_cond`` with tile semantics
            (repeating the full warm batch ``[b_0, ..., b_{M-1}]`` ``repeats`` times along dim 0,
            matching ``tensor.repeat(repeats, 1, ...)``). When omitted, Tensors, dicts, and
            lists/tuples of Tensors are tiled automatically.
    """

    def __init__(
        self,
        velocity_fn,
        *,
        steps: int,
        horizon: int,
        execute_steps: int,
        schedule=None,
        update: str = "affine",
        tail_state_init: str = "stage_residual",
        repeat_cond=None,
    ):
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        if type(horizon) is not int or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        if type(execute_steps) is not int or not 1 <= execute_steps <= horizon:
            raise ValueError("execute_steps must satisfy 1 <= execute_steps <= horizon")
        if update not in ("affine", "jacobi", "euler_prefix"):
            raise ValueError(f"Unknown trajectory update {update!r}")
        if tail_state_init not in ("stage_residual", "endpoint_bridge"):
            raise ValueError(f"Unknown tail_state_init {tail_state_init!r}")

        if schedule is None:
            grid = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64)
            self.descending = False
            remaining = 1.0 - grid
        else:
            grid = torch.as_tensor(schedule, dtype=torch.float64).detach().cpu().clone()
            if grid.ndim != 1 or len(grid) != steps + 1 or not torch.isfinite(grid).all():
                raise ValueError("schedule must be a finite 1D tensor of length steps + 1")
            if (grid[:-1] < grid[1:]).all() and grid[0] == 0.0 and grid[-1] == 1.0:
                self.descending = False
                remaining = 1.0 - grid
            elif (grid[:-1] > grid[1:]).all() and grid[-1] == 0.0:
                self.descending = True
                remaining = grid
            else:
                raise ValueError(
                    "schedule must strictly ascend from 0 to 1 or strictly descend to 0"
                )

        self.velocity_fn = velocity_fn
        self.steps = steps
        self.horizon = horizon
        self.execute_steps = execute_steps
        self.schedule = grid
        self.velocity_sign = -1 if self.descending else 1
        self.update = update
        self.tail_state_init = tail_state_init
        self.repeat_cond = repeat_cond
        self.scan = AffineScan(remaining)
        self.state = None
        self.last_stats = {}

    @property
    def history(self):
        return None if self.state is None else self.state.trajectory

    @property
    def valid(self):
        return None if self.state is None else self.state.valid

    def reset(self, mask=None):
        """Reset all slots (``mask=None``) or selected boolean batch slots."""
        if mask is None:
            self.state = None
        elif self.state is not None:
            mask = torch.as_tensor(mask, device=self.valid.device, dtype=torch.bool)
            if mask.shape != self.valid.shape:
                raise ValueError("reset mask must match the batch size")
            self.state = ActionState(self.history, self.valid & ~mask, self.state.signature)
        self.last_stats = {}

    def _select_cond(self, cond, indices):
        if cond is None:
            return None
        if isinstance(cond, torch.Tensor):
            return cond[indices]
        if isinstance(cond, dict):
            return {k: self._select_cond(v, indices) for k, v in cond.items()}
        if isinstance(cond, (list, tuple)) and not hasattr(cond, "_fields"):
            return type(cond)(self._select_cond(v, indices) for v in cond)
        return cond

    def _tile_cond(self, cond, repeats):
        if self.repeat_cond is not None:
            return self.repeat_cond(cond, repeats)
        if cond is None:
            return None
        if isinstance(cond, torch.Tensor):
            return cond.repeat(repeats, *([1] * (cond.ndim - 1)))
        if isinstance(cond, dict):
            return {k: self._tile_cond(v, repeats) for k, v in cond.items()}
        if isinstance(cond, (list, tuple)) and not hasattr(cond, "_fields"):
            return type(cond)(self._tile_cond(v, repeats) for v in cond)
        return cond

    def _call_velocity(self, actions, times, cond):
        vel = self.velocity_fn(actions, times, cond)
        if not isinstance(vel, torch.Tensor) or vel.shape != actions.shape:
            raise ValueError(
                f"velocity_fn must return a Tensor of shape {tuple(actions.shape)}, "
                f"got {tuple(vel.shape) if isinstance(vel, torch.Tensor) else type(vel).__name__}"
            )
        if not vel.is_floating_point():
            raise ValueError(
                f"velocity_fn must return a real floating-point Tensor, got {vel.dtype}"
            )
        if vel.device != actions.device:
            raise ValueError(
                f"velocity_fn returned tensor on {vel.device}, expected {actions.device}"
            )
        require_finite(vel)
        return vel

    def _sequential(self, noise, cond, acc_dtype):
        batch = noise.shape[0]
        grid_model = self.schedule.to(device=noise.device, dtype=noise.dtype)
        grid_acc = self.schedule.to(device=noise.device, dtype=acc_dtype)
        deltas = (
            (grid_acc[:-1] - grid_acc[1:]) if self.descending else (grid_acc[1:] - grid_acc[:-1])
        )
        trajectory = [noise.to(acc_dtype)]
        for i in range(self.steps):
            times = torch.full(
                (batch,), grid_model[i].item(), device=noise.device, dtype=noise.dtype
            )
            vel = self._call_velocity(trajectory[-1].to(noise.dtype), times, cond)
            trajectory.append(trajectory[-1] + self.velocity_sign * deltas[i] * vel.to(acc_dtype))
        return torch.stack(trajectory)

    @torch.no_grad()
    def step(
        self,
        cond,
        *,
        noise: torch.Tensor,
        execute_steps: int | None = None,
        reset_mask=None,
    ) -> torch.Tensor:
        """Advance one replanning step and return the denoised chunk ``[B, H_pad, d]``.

        Cold slots run native N-step sequential initialization; warm slots run
        streaming alignment, one batched forward pass (NFE = 1), and parallel
        reconstruction. Slice ``chunk[:, :execute_steps]`` for execution.
        """
        if not isinstance(noise, torch.Tensor) or not noise.is_floating_point():
            raise ValueError("noise must be a floating-point Tensor")
        if (
            noise.ndim != 3
            or noise.shape[1] < self.horizon
            or noise.shape[0] < 1
            or noise.shape[2] < 1
        ):
            raise ValueError("noise must have shape [batch >= 1, >=horizon, action_dim >= 1]")
        require_finite(noise)
        advance = self.execute_steps if execute_steps is None else execute_steps
        if type(advance) is not int or not 0 <= advance <= self.horizon:
            raise ValueError("execute_steps must satisfy 0 <= execute_steps <= horizon")

        batch = noise.shape[0]
        acc_dtype = accumulation_dtype(noise)
        sig = tensor_signature(noise)
        if self.state is None or self.state.signature != sig:
            history = torch.empty(
                (self.steps + 1, *noise.shape), device=noise.device, dtype=acc_dtype
            )
            valid = torch.zeros(batch, device=noise.device, dtype=torch.bool)
        else:
            history = self.state.trajectory
            valid = self.state.valid.clone()

        if reset_mask is not None:
            mask = torch.as_tensor(reset_mask, device=noise.device, dtype=torch.bool)
            if mask.shape != (batch,):
                raise ValueError("reset_mask must have shape [batch]")
            valid = valid & ~mask

        warm_idx = torch.nonzero(valid, as_tuple=True)[0]
        cold_idx = torch.nonzero(~valid, as_tuple=True)[0]
        next_history = torch.empty_like(history)
        nfe = 0

        if len(cold_idx):
            cold_cond = self._select_cond(cond, cold_idx)
            next_history[:, cold_idx] = self._sequential(noise[cold_idx], cold_cond, acc_dtype)
            nfe += self.steps

        if len(warm_idx):
            remaining, _, _ = self.scan.tensors(noise)
            candidates = align_trajectory(
                history[:, warm_idx],
                noise[warm_idx],
                remaining,
                advance,
                self.horizon,
                tail_state_init=self.tail_state_init,
                check_remaining=False,
            )
            warm_count = len(warm_idx)
            grid = self.schedule[:-1].to(device=noise.device, dtype=noise.dtype)
            times = grid.repeat_interleave(warm_count)
            batched_actions = candidates[:-1].flatten(0, 1).to(noise.dtype)
            warm_cond = self._tile_cond(self._select_cond(cond, warm_idx), self.steps)
            velocities = self._call_velocity(batched_actions, times, warm_cond).unflatten(
                0, (self.steps, warm_count)
            )
            updated = update_trajectory(
                self.scan,
                candidates,
                velocities,
                self.update,
                velocity_sign=self.velocity_sign,
                sigmas=self.schedule if self.descending else None,
            )
            next_history[:, warm_idx] = updated.to(acc_dtype)
            nfe += 1

        action = next_history[-1].to(noise.dtype).detach().clone()
        require_finite(next_history, action)
        self.state = ActionState(
            next_history.detach().clone(),
            torch.ones(batch, device=noise.device, dtype=torch.bool),
            sig,
        )
        self.last_stats = {
            "cold_slots": int(len(cold_idx)),
            "warm_slots": int(len(warm_idx)),
            "nfe": nfe,
        }
        return action
