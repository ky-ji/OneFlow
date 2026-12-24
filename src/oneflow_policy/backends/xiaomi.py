"""Xiaomi-Robotics-0 action boundary; OneFlow uses the single shared core."""

from dataclasses import dataclass

import torch

from oneflow_policy.backends.registry import validate_xiaomi_fields
from oneflow_policy.core.alignment import align_trajectory, couple_noise
from oneflow_policy.core.scan import AffineScan
from oneflow_policy.core.state import require_finite, tensor_signature
from oneflow_policy.samplers.oneflow import update_trajectory


@dataclass(frozen=True)
class BackendConfig:
    steps: int = 5
    method: str = "oneflow"
    update: str | None = "affine"
    noise_coupling: str = "shift"
    route: str = "oneflow"
    advance: int = 1
    active_horizon: int = 8
    active_dim: int = 7
    expected_model_dtype: str = "bfloat16"
    temporal_alignment: bool = True
    history_representation: str = "full"

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("Xiaomi requires positive integer steps; official inference uses N5")
        if self.method not in ("native", "oneflow"):
            raise ValueError("Unsupported Xiaomi sampling method")
        if self.method == "oneflow" and (
            self.update not in ("affine", "euler_prefix", "jacobi")
            or self.noise_coupling != "shift"
        ):
            raise ValueError("Xiaomi OneFlow requires a supported update and cached source")
        if self.noise_coupling not in ("none", "shift"):
            raise ValueError("Unsupported Xiaomi noise coupling")
        validate_xiaomi_fields(
            method=self.method,
            active_horizon=self.active_horizon,
            active_dim=self.active_dim,
            advance=self.advance,
            model_dtype=self.expected_model_dtype,
            temporal_alignment=self.temporal_alignment,
            history_representation=self.history_representation,
        )


class StreamingSampler:
    """One episode/one environment; cached nodes are normalized padded actions.

    The upstream native Euler path accumulates in the source dtype, including
    BF16. Warm OneFlow scans accumulate in FP32, then cast each model input and
    returned action to the native dtype. All 32 channels are retained: the native
    DiT applies its action mask before projection and the processor decodes D7.
    """

    def __init__(self, config):
        self.config = config
        self.scan = AffineScan([1 - i / config.steps for i in range(config.steps + 1)])
        self.history = None
        self.signature = None
        self.last_metrics = {}

    def reset(self):
        self.history = None
        self.signature = None
        self.last_metrics = {}

    def sequential(self, noise, velocity):
        nodes = [noise.clone()]
        for step in range(self.config.steps):
            # Keep native multiplication/division order and timestep dtype.
            t = torch.ones((len(noise), 1, 1), device=noise.device, dtype=noise.dtype)
            t = t * step / self.config.steps
            nodes.append(nodes[-1] + velocity(nodes[-1], t) * (1.0 / self.config.steps))
        return torch.stack(nodes)

    def warm_update(self, history, noise, velocity, *, check_finite=True):
        """Shared warm math, also used by captured operator execution."""
        c = self.config
        remaining, _, _ = self.scan.tensors(noise)
        if c.history_representation == "endpoints":
            # Reconstruct intermediate stages from endpoints before temporal alignment.
            time = (1 - remaining / remaining[0]).reshape(-1, 1, 1, 1)
            source, endpoint = history.to(remaining.dtype)
            history = (1 - time) * source + time * endpoint
        candidates = (
            align_trajectory(
                history, noise, remaining, c.advance, c.active_horizon, check_remaining=False
            )
            if c.temporal_alignment
            else history.to(remaining.dtype).clone()
        )
        t = torch.ones((c.steps, 1, 1), device=noise.device, dtype=noise.dtype)
        t = t * torch.arange(c.steps, device=noise.device).view(-1, 1, 1) / c.steps
        actions = candidates[:-1].flatten(0, 1).to(noise.dtype)
        velocities = velocity(actions, t.to(noise.dtype)).unsqueeze(1)
        return update_trajectory(
            self.scan, candidates, velocities, c.update, check_finite=check_finite
        )

    def commit(self, nodes, noise, *, warm, calls, rows, finite=None):
        # Own the next history before publishing it; graph outputs may be reused.
        stored = nodes[[0, -1]] if self.config.history_representation == "endpoints" else nodes
        history = stored.detach().clone() if self.config.noise_coupling == "shift" else None
        action = nodes[-1].to(noise.dtype).clone()
        if finite is None:
            require_finite(nodes, action)
        elif not bool(finite) or not bool(torch.isfinite(action).all()):
            raise ValueError("Nonfinite Xiaomi model output; history not committed")
        self.history = history
        self.signature = tensor_signature(noise)
        self.last_metrics = dict(cold=not warm, action_forward_calls=calls, action_rows=rows)
        return action

    @torch.no_grad()
    def sample(self, noise, velocity):
        c = self.config
        if noise.shape != (1, c.active_horizon, 32):
            raise ValueError("Expected Xiaomi source [1,configured_horizon,32] with native padding")
        if noise.dtype != getattr(torch, c.expected_model_dtype):
            raise ValueError("Xiaomi source dtype conflicts with configured model dtype")
        require_finite(noise)
        signature = tensor_signature(noise)
        warm = self.history is not None and self.signature == signature
        calls, rows = 0, 0

        def counted(actions, time):
            nonlocal calls, rows
            calls += 1
            rows += len(actions)
            result = velocity(actions.to(noise.dtype), time.to(noise.dtype))
            if result.shape != actions.shape or result.dtype != noise.dtype:
                raise ValueError("Xiaomi velocity shape/dtype conflicts with native actions")
            require_finite(result)
            return result

        if not warm or c.noise_coupling == "none":
            nodes = self.sequential(noise, counted)
        elif c.method == "native":
            source = couple_noise(self.history[0], noise, c.advance, c.active_horizon)
            nodes = self.sequential(source.to(noise.dtype), counted)
        else:
            nodes = self.warm_update(self.history, noise, counted)
        return self.commit(nodes, noise, warm=warm, calls=calls, rows=rows)
