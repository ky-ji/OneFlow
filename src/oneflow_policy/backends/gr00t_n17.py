# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Modified by OneFlow Authors for OneFlow rolling-pipeline integration.
"""N1.7 action-head boundary using the shared alignment and affine scan core.

Upstream Native remains callable without any sampler replacement. The OneFlow
hook changes only action sampling; the N1.7 processor, backbone and decoder stay
owned by Isaac-GR00T. RTC/inpainting is an independent protocol and is rejected.
"""

from dataclasses import dataclass
from types import MethodType

import torch

from oneflow_policy.core.alignment import align_trajectory
from oneflow_policy.core.scan import AffineScan
from oneflow_policy.core.state import require_finite, tensor_signature
from oneflow_policy.samplers.oneflow import update_trajectory


@dataclass(frozen=True)
class N17Config:
    steps: int = 4
    active_horizon: int = 8
    execute_steps: int = 1
    update: str = "affine"

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("steps must be a positive integer")
        if type(self.active_horizon) is not int or self.active_horizon < 1:
            raise ValueError("active_horizon must be a positive integer")
        if (
            type(self.execute_steps) is not int
            or not 1 <= self.execute_steps <= self.active_horizon
        ):
            raise ValueError("Execution prefix exceeds the active action horizon")
        if self.update not in ("affine", "jacobi", "euler_prefix"):
            raise ValueError("Unknown shared-core update")


class N17Sampler:
    def __init__(self, config):
        self.config = config
        self.scan = AffineScan([1 - i / config.steps for i in range(config.steps + 1)])
        self.history = self.valid = self.signature = None
        self.last_stats = {}
        self.engine = None
        self._fully_valid_mask = None

    def reset(self, options=None):
        mask = (options or {}).get("reset_mask")
        if mask is None:
            self.history = self.valid = self.signature = None
        elif self.valid is not None:
            mask = torch.as_tensor(mask, device=self.valid.device, dtype=torch.bool)
            if mask.shape != self.valid.shape:
                raise ValueError("reset_mask does not match the model batch")
            # Policy inference creates inference tensors. A reset RPC runs
            # outside that context, so replace the mask without mutating it.
            self.valid = self.valid & ~mask
        self.last_stats = {}
        return {}

    @staticmethod
    def velocity(head, actions, times, context):
        vl, state, embodiment, image_mask, attention_mask = context
        actions = actions.to(vl.dtype)
        features = head.action_encoder(actions, times, embodiment)
        if head.config.add_pos_embed:
            positions = torch.arange(features.shape[1], device=features.device)
            features = features + head.position_embedding(positions).unsqueeze(0)
        kwargs = dict(
            hidden_states=torch.cat((state, features), dim=1),
            encoder_hidden_states=vl,
            timestep=times,
        )
        if head.config.use_alternate_vl_dit:
            kwargs.update(image_mask=image_mask, backbone_attention_mask=attention_mask)
        prediction = head.action_decoder(head.model(**kwargs), embodiment)
        return prediction[:, -head.action_horizon :]

    @staticmethod
    def select(context, indices):
        return tuple(x[indices] if x is not None else None for x in context)

    @staticmethod
    def repeat(context, count):
        return tuple(
            x.repeat(count, *([1] * (x.ndim - 1))) if x is not None else None for x in context
        )

    @staticmethod
    def broadcast(context, count):
        """Read-only stage context: a single robot needs views rather than copies."""
        return tuple(
            (
                x.expand(count, *x.shape[1:])
                if len(x) == 1
                else x.repeat(count, *([1] * (x.ndim - 1)))
            )
            if x is not None
            else None
            for x in context
        )

    def evaluate_velocity(self, head, actions, times, context, *, stages=1):
        if self.engine is not None:
            return self.engine.velocity(head, actions, times, context, stages=stages)
        return self.velocity(head, actions, times, context)

    def warm_update(
        self,
        head,
        history,
        noise,
        context,
        *,
        velocity_fn=None,
        check_finite=True,
        times=None,
        alignment_fn=None,
        update_fn=None,
        repeat_fn=None,
    ):
        """Pure shared-core update, also used inside the optional warm CUDA graph."""
        cfg, count = self.config, len(noise)
        candidates = (alignment_fn or self.align_warm)(history, noise)
        if times is None:
            times = torch.tensor(
                [int(i / cfg.steps * head.num_timestep_buckets) for i in range(cfg.steps)],
                device=noise.device,
            ).repeat_interleave(count)
        if velocity_fn is None:

            def velocity_fn(a, t, c):
                return self.evaluate_velocity(head, a, t, c, stages=cfg.steps)

        velocity = velocity_fn(
            candidates[:-1].flatten(0, 1), times, (repeat_fn or self.repeat)(context, cfg.steps)
        ).unflatten(0, (cfg.steps, count))
        if update_fn is not None:
            return update_fn(candidates, velocity)
        return self.finish_warm(candidates, velocity, check_finite=check_finite)

    def align_warm(self, history, noise):
        remaining, _, _ = self.scan.tensors(history)
        return align_trajectory(
            history,
            noise,
            remaining,
            self.config.execute_steps,
            self.config.active_horizon,
            check_remaining=False,
        )

    def finish_warm(self, candidates, velocity, *, check_finite=True):
        result = update_trajectory(
            self.scan, candidates, velocity, self.config.update, check_finite=check_finite
        )
        if not check_finite:
            finite = torch.isfinite(candidates).all() & torch.isfinite(velocity).all()
            return result, finite & torch.isfinite(result).all()
        return result

    def _commit(
        self,
        head,
        trajectory,
        signature,
        context,
        cold_slots,
        warm_slots,
        calls,
        *,
        finite=None,
        cpu_action=False,
        action_packet=None,
        own_context=False,
    ):
        from transformers.feature_extraction_utils import BatchFeature

        cfg = self.config
        # Queue candidate copies before waiting for the finite flag. Publication
        # remains transactional: a rejected result never replaces valid history.
        history = trajectory.detach().clone()
        valid = torch.ones(len(trajectory[0]), dtype=torch.bool, device=trajectory.device)
        action_shape = trajectory[-1].shape
        if own_context:
            context = tuple(
                x.clone() if index < 2 and isinstance(x, torch.Tensor) else x
                for index, x in enumerate(context)
            )
        if cpu_action:
            if finite is None:
                raise ValueError("CPU action handoff requires a finite flag")
            # Transfer the flag and action in one packet and wait only once.
            if action_packet is None:
                action_packet = torch.cat(
                    (trajectory[-1].float().flatten(), finite.reshape(1).float())
                )
            packet = action_packet.cpu()
            if not bool(packet[-1]):
                raise ValueError("Nonfinite sampler input or model output; state not committed")
            action = packet[:-1].view(action_shape)
        else:
            action = trajectory[-1].clone()
            if finite is not None and not bool(finite):
                raise ValueError("Nonfinite sampler input or model output; state not committed")
        self.history, self.valid = history, valid
        self.signature = signature
        self._fully_valid_mask = self.valid
        self.last_stats = dict(
            method="oneflow",
            steps=cfg.steps,
            cold_slots=cold_slots,
            warm_slots=warm_slots,
            velocity_calls=calls,
            velocity_rows=(cold_slots + warm_slots) * cfg.steps,
            active_horizon=cfg.active_horizon,
            execute_steps=cfg.execute_steps,
            model_horizon=head.action_horizon,
            model_dim=head.action_dim,
        )
        return BatchFeature(
            data={
                "action_pred": action,
                "backbone_features": context[0],
                "state_features": context[1],
            }
        )

    def validate_request(self, head, action_input, options=None):
        if action_input is not None and "action" in action_input:
            raise ValueError("N1.7 OneFlow evaluation does not implement RTC/inpainting")
        if (options or {}).get(
            "advance_steps", self.config.execute_steps
        ) != self.config.execute_steps:
            raise ValueError("Execution advance differs from the fixed N1.7 protocol")
        if self.config.active_horizon > head.action_horizon:
            raise ValueError("Active horizon exceeds the checkpoint model horizon")

    def noise(self, head, reference):
        return torch.randn(
            len(reference),
            head.action_horizon,
            head.action_dim,
            dtype=reference.dtype,
            device=reference.device,
        )

    @torch.no_grad()
    def sample(
        self,
        head,
        backbone_features,
        state_features,
        embodiment_id,
        backbone_output,
        action_input,
        options=None,
    ):
        cfg = self.config
        self.validate_request(head, action_input, options)
        context = (
            backbone_features,
            state_features,
            embodiment_id,
            backbone_output.get("image_mask"),
            backbone_output.get("backbone_attention_mask"),
        )
        batch = len(backbone_features)
        noise = self.noise(head, backbone_features)
        signature = tensor_signature(noise)
        history = self.history if self.signature == signature else None
        if (
            self.engine is not None
            and self.engine.warm_graph
            and history is not None
            and self.valid is self._fully_valid_mask
        ):
            # Only _commit creates this exact mask object. Any reset/replacement
            # invalidates the marker, so no device-to-host all() is needed here.
            trajectory = self.engine.warm_trajectory(self, head, history, noise, context)
            return self._commit(head, trajectory, signature, context, 0, batch, 1)
        valid = (
            self.valid.clone()
            if self.signature == signature and self.valid is not None
            else torch.zeros(batch, dtype=torch.bool, device=noise.device)
        )
        cold, warm = ~valid, valid
        trajectory = torch.empty(
            cfg.steps + 1, *noise.shape, dtype=torch.float32, device=noise.device
        )
        calls = 0
        # Preserve upstream BF16 Euler order for each cold slot, including all
        # 40x132 padded model coordinates. Store the traversed stages in FP32.
        if cold.any():
            actions = noise[cold]
            cold_context = self.select(context, cold)
            trajectory[0, cold] = actions.float()
            for stage in range(cfg.steps):
                times = torch.full(
                    (len(actions),),
                    int(stage / cfg.steps * head.num_timestep_buckets),
                    device=noise.device,
                    dtype=torch.long,
                )
                actions = actions + (1.0 / cfg.steps) * self.evaluate_velocity(
                    head, actions, times, cold_context
                )
                trajectory[stage + 1, cold] = actions.float()
                calls += 1
        if warm.any():
            trajectory[:, warm] = self.warm_update(
                head, history[:, warm], noise[warm], self.select(context, warm)
            )
            calls += 1
        require_finite(trajectory)
        # Commit only a fully finite result; previous state survives failures.
        return self._commit(
            head, trajectory, signature, context, int(cold.sum()), int(warm.sum()), calls
        )


def attach_policy(policy, *, method="native", config=None):
    """Attach OneFlow transactionally to a loaded GR00T N1.7 policy.

    On failure, restores original action-head and policy reset bindings so
    callers can safely retry. Call :func:`detach_policy` to revert cleanly.
    """
    if method not in ("native", "oneflow"):
        raise ValueError("N1.7 supports method='native' or method='oneflow'")
    head = policy.model.action_head
    if hasattr(head, "_oneflow_n17_sampler") or hasattr(head, "_oneflow_n17_restore"):
        raise ValueError("N1.7 policy hook is already attached; call detach_policy first")
    if method == "native":
        if config is not None:
            original_steps = head.num_inference_timesteps

            def restore_native():
                head.num_inference_timesteps = original_steps
                head.__dict__.pop("_oneflow_n17_restore", None)

            head.num_inference_timesteps = config.steps
            head._oneflow_n17_restore = restore_native
        return None
    config = config or N17Config()
    if config.active_horizon != len(policy.modality_configs["action"].delta_indices):
        raise ValueError("Active horizon must equal the checkpoint processor action horizon")
    sampler = N17Sampler(config)

    had_head_override = "get_action_with_features" in head.__dict__
    original_head_get_action = head.__dict__.get("get_action_with_features")
    had_policy_reset = "reset" in policy.__dict__
    original_policy_reset = policy.__dict__.get("reset")
    original_reset = policy.reset

    def restore():
        if had_head_override:
            head.get_action_with_features = original_head_get_action
        else:
            head.__dict__.pop("get_action_with_features", None)
        if had_policy_reset:
            policy.reset = original_policy_reset
        else:
            policy.__dict__.pop("reset", None)
        head.__dict__.pop("_oneflow_n17_sampler", None)
        head.__dict__.pop("_oneflow_n17_restore", None)

    def sample(self, **kwargs):
        return sampler.sample(self, **kwargs)

    def reset(self, options=None):
        result = original_reset(options)
        sampler.reset(options)
        return result

    head.get_action_with_features = MethodType(sample, head)
    head._oneflow_n17_sampler = sampler
    head._oneflow_n17_restore = restore
    policy.reset = MethodType(reset, policy)
    try:
        from oneflow_policy.infer import attach_from_environment

        attach_from_environment("gr00t_n17", policy.model, sampler)
    except BaseException:
        restore()
        raise
    return sampler


def detach_policy(policy):
    """Remove an attached OneFlow N1.7 sampler and restore native policy methods."""
    owner = getattr(policy.model, "_oneflow_infer", None)
    if owner is not None:
        owner.close()
    head = policy.model.action_head
    restore = getattr(head, "_oneflow_n17_restore", None)
    if restore is not None:
        restore()
    else:
        head.__dict__.pop("_oneflow_n17_sampler", None)
