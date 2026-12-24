"""Flow-matching (RoboMimic / MFP) serial and streaming sampler; caller owns encoder and RNG."""

from dataclasses import dataclass

import torch

from oneflow_policy.backends.registry import validate_mfp_fields
from oneflow_policy.core.alignment import align_trajectory, couple_noise
from oneflow_policy.core.scan import AffineScan
from oneflow_policy.core.state import ActionState, require_finite, tensor_signature
from oneflow_policy.samplers.oneflow import update_trajectory

_DEFAULT_NOISE_COUPLING = object()
_DEFAULT_TAIL_NOISE = object()


@dataclass(frozen=True)
class MFPConfig:
    steps: int = 8
    horizon: int = 16
    advance: int = 4
    method: str = "oneflow"
    update: str | None = "affine"
    noise_coupling: str = "shift"
    tail_noise: str = "gaussian"
    tail_state_init: str = "stage_residual"

    def __post_init__(self):
        if type(self.steps) is not int or self.steps not in (1, 4, 5, 8, 10, 20):
            raise ValueError("MFP supports N in (1, 4, 5, 8, 10, 20)")
        if self.method not in ("native", "oneflow") or (
            self.method == "oneflow" and self.steps not in (1, 4, 8, 10, 20)
        ):
            raise ValueError("Unsupported MFP method/step configuration")
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError("MFP horizon must be a positive integer")
        if type(self.advance) is not int or not 1 <= self.advance <= self.horizon:
            raise ValueError("Invalid action advance")
        if self.noise_coupling not in ("none", "shift"):
            raise ValueError("Invalid noise coupling")
        if self.method == "oneflow":
            if self.update not in ("affine", "jacobi", "euler_prefix"):
                raise ValueError("Invalid MFP update")
            if self.noise_coupling != "shift":
                raise ValueError("OneFlow requires shift noise coupling")
        elif self.update not in (None, "affine", "jacobi", "euler_prefix"):
            raise ValueError("Invalid MFP update")
        validate_mfp_fields(
            method=self.method,
            tail_noise=self.tail_noise,
            tail_state_init=self.tail_state_init,
        )


class StreamingSampler:
    def __init__(
        self,
        flow_map,
        encoder,
        steps,
        horizon,
        advance=1,
        method="native",
        update="affine",
        noise_coupling=_DEFAULT_NOISE_COUPLING,
        tail_noise=_DEFAULT_TAIL_NOISE,
        tail_state_init="stage_residual",
        engine=None,
    ):
        if type(steps) is not int or steps not in (1, 4, 5, 8, 10, 20):
            raise ValueError("MFP supports N in (1, 4, 5, 8, 10, 20)")
        if method not in ("native", "oneflow") or (
            method == "oneflow" and steps not in (1, 4, 8, 10, 20)
        ):
            raise ValueError("Unsupported MFP method/step configuration")
        if type(advance) is not int or not 1 <= advance <= horizon:
            raise ValueError("Invalid action advance")
        if noise_coupling is _DEFAULT_NOISE_COUPLING:
            noise_coupling = "shift" if method == "oneflow" else "none"
        if method == "native" and update is None:
            update = "affine"
        if update not in ("affine", "jacobi", "euler_prefix") or noise_coupling not in (
            "none",
            "shift",
        ):
            raise ValueError("Invalid update or noise coupling")
        if method == "oneflow" and noise_coupling != "shift":
            raise ValueError("OneFlow requires shift noise coupling")
        self.flow_map, self.encoder = flow_map, encoder
        self.steps, self.horizon, self.advance = steps, horizon, advance
        self.method, self.update, self.noise_coupling = method, update, noise_coupling
        if tail_noise is _DEFAULT_TAIL_NOISE:
            tail_noise = "gaussian" if method == "oneflow" else "source"
        validate_mfp_fields(
            method=method,
            tail_noise=tail_noise,
            tail_state_init=tail_state_init,
        )
        self.tail_noise, self.tail_state_init = tail_noise, tail_state_init
        self.scan = AffineScan([1 - i / steps for i in range(steps + 1)])
        self.state = None
        self.calls = self.rows = 0
        self.engine = engine
        if engine is None:
            from oneflow_policy.infer import attach_from_environment

            attach_from_environment("mfp", flow_map, self)

    @property
    def history(self):
        return None if self.state is None else self.state.trajectory

    @property
    def valid(self):
        return None if self.state is None else self.state.valid

    def reset(self, mask=None):
        if mask is None:
            self.state = None
        elif self.state is not None:
            mask = torch.as_tensor(mask, device=self.valid.device, dtype=torch.bool)
            if mask.shape != self.valid.shape:
                raise ValueError("Reset mask must match the fixed slot batch")
            self.state = ActionState(self.history, self.valid & ~mask, self.state.signature)

    def velocity(self, times, actions, conditioning):
        self.calls += 1
        self.rows += len(actions)
        result = (
            self.flow_map.get_velocity(times, actions, conditioning)
            if self.engine is None
            else self.engine(times=times, actions=actions, conditioning=conditioning)
        )
        if result.shape != actions.shape:
            raise ValueError("MFP velocity/action shapes disagree")
        require_finite(result)
        return result

    def sequential(self, noise, conditioning):
        trajectory = [noise]
        batch = len(noise)
        for i in range(self.steps):
            times = torch.full((batch,), i / self.steps, device=noise.device)
            trajectory.append(
                trajectory[-1] + self.velocity(times, trajectory[-1], conditioning) / self.steps
            )
        return torch.stack(trajectory)

    @torch.no_grad()
    def sample(self, noise, obs, *, advance=None, reset_mask=None, generator=None):
        if noise.ndim != 3 or noise.shape[1] != self.horizon or len(noise) < 1:
            raise ValueError("Expected nonempty [batch, horizon, action_dim] source")
        if noise.dtype != torch.float32:
            raise ValueError("MFP solver preserves FP32 trajectory inputs")
        if advance is not None and advance != self.advance:
            raise ValueError("Variable execution advance is not supported for this sampler")
        if self.engine is not None and hasattr(self.engine, "sample"):
            result = self.engine.sample(noise, obs, reset_mask=reset_mask, generator=generator)
            if result is not NotImplemented:
                return result
        require_finite(noise)
        previous_state = self.state
        try:
            if reset_mask is not None:
                self.reset(reset_mask)
            encoder = getattr(self.engine, "encode", self.encoder)
            conditioning = encoder(obs, None)
            require_finite(conditioning)
            if self.method == "native" and self.noise_coupling == "none":
                trajectory = self.sequential(noise, conditioning)
                require_finite(trajectory)
                return trajectory[-1].clone()
            signature = tensor_signature(noise)
            batch = len(noise)
            state = self.state
            if state is None or state.signature != signature:
                state = ActionState(
                    noise.new_zeros((self.steps + 1, *noise.shape)),
                    torch.zeros(batch, device=noise.device, dtype=torch.bool),
                    signature,
                )
            trajectory = state.trajectory.clone()
            cold = ~state.valid
            if cold.any():
                trajectory[:, cold] = self.sequential(noise[cold], conditioning[cold])
            warm = state.valid
            if warm.any():
                previous = state.trajectory[:, warm]
                if self.method == "native":
                    source = couple_noise(previous[0], noise[warm], self.advance, self.horizon)
                    updated = self.sequential(source, conditioning[warm])
                else:
                    remaining, _, _ = self.scan.tensors(previous)
                    fresh = noise[warm]
                    if self.tail_noise == "gaussian":
                        fresh = fresh.clone()
                        fresh[:, -self.advance :, :] = torch.randn(
                            (len(fresh), self.advance, fresh.shape[-1]),
                            device=fresh.device,
                            dtype=fresh.dtype,
                            generator=generator,
                        )
                    candidates = align_trajectory(
                        previous,
                        fresh,
                        remaining,
                        self.advance,
                        self.horizon,
                        tail_state_init=self.tail_state_init,
                        check_remaining=False,
                    )
                    count = int(warm.sum())
                    times = (
                        torch.arange(self.steps, device=noise.device, dtype=torch.float32)
                        .div(self.steps)
                        .repeat_interleave(count)
                    )
                    repeated = conditioning[warm].repeat(
                        self.steps, *([1] * (conditioning.ndim - 1))
                    )
                    velocities = self.velocity(
                        times, candidates[:-1].flatten(0, 1), repeated
                    ).unflatten(0, (self.steps, count))
                    updated = update_trajectory(self.scan, candidates, velocities, self.update)
                trajectory[:, warm] = updated
            require_finite(trajectory)
            self.state = ActionState(
                trajectory.detach().clone(), torch.ones_like(state.valid), signature
            )
            return trajectory[-1].clone()
        except BaseException:
            self.state = previous_state
            raise
