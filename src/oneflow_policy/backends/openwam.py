# SPDX-License-Identifier: Apache-2.0
# Copyright (c) OpenWAM Authors.
# Modified by OneFlow Authors for self-contained OneFlow integration.
"""Self-contained OpenWAM isolated first-frame OneFlow adapter.

Works directly with an unmodified upstream OpenWAM DualSystemSelfAttnArchitecture
via :func:`attach_policy` and :func:`detach_policy`.
"""

from dataclasses import dataclass
from types import MethodType

import torch
from torch import nn

from oneflow_policy.backends.openwam_stages import History
from oneflow_policy.backends.registry import validate_openwam_fields
from oneflow_policy.core.alignment import align_trajectory, couple_noise
from oneflow_policy.core.scan import AffineScan
from oneflow_policy.core.state import require_finite
from oneflow_policy.samplers.oneflow import update_trajectory


class _AccumulatedStages:
    """Delegate native Euler traversal while honoring explicit action precision."""

    def __init__(self, native, dtype):
        self.native, self.dtype = native, dtype

    def __getattr__(self, name):
        return getattr(self.native, name)

    def full(self, *args, **kwargs):
        video, action, snapshots = self.native.full(*args, **kwargs)
        return video.to(self.dtype), action.to(self.dtype), snapshots


@dataclass(frozen=True)
class BackendConfig:
    steps: int
    advance: int
    active_horizon: int
    active_dim: int
    method: str
    update: str | None
    noise_coupling: str
    route: str | None = None
    expected_model_dtype: str | None = None
    visual_conditioning: str = "first_frame"
    accumulation_dtype: str = "float32"

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("OpenWAM requires a positive integer step count")
        if type(self.advance) is not int or not 1 <= self.advance <= self.active_horizon:
            raise ValueError("OpenWAM advance must satisfy 1 <= advance <= active_horizon")
        if self.method not in ("native", "oneflow"):
            raise ValueError("OpenWAM method must be 'native' or 'oneflow'")
        if self.noise_coupling not in ("none", "shift"):
            raise ValueError("OpenWAM noise_coupling must be 'none' or 'shift'")
        if self.method == "oneflow":
            if self.update not in ("affine", "jacobi", "euler_prefix"):
                raise ValueError(
                    "OpenWAM OneFlow requires update in ('affine', 'jacobi', 'euler_prefix')"
                )
            if self.noise_coupling != "shift":
                raise ValueError("OpenWAM OneFlow requires noise_coupling='shift'")
        validate_openwam_fields(
            model_dtype=self.expected_model_dtype,
            accumulation_dtype=self.accumulation_dtype,
            visual_conditioning=self.visual_conditioning,
        )
        if self.route is None:
            resolved = (
                "sequential"
                if self.method == "native" and self.noise_coupling == "none"
                else self.method
            )
            object.__setattr__(self, "route", resolved)


class OneFlowDenoiser(nn.Module):
    """OneFlow rolling-pipeline denoiser for isolated first-frame OpenWAM."""

    @staticmethod
    def _validate_request_input(*tensors):
        require_finite(*tensors)

    @staticmethod
    def _validate_request_output(*tensors):
        require_finite(*tensors)

    def __init__(self, config: BackendConfig):
        super().__init__()
        self.config = config
        self.engine = None
        self._env_checked = False
        self.reset()

    def reset(self, mask=None):
        if mask is not None:
            raise ValueError(
                "OpenWAM supports single-episode execution; partial reset is unsupported"
            )
        self.history = None
        self.last_stats = {}
        self.signature = self.scan = self._noise_generator = self._noise_key = None

    @property
    def _is_uncoupled_native(self):
        return self.config.method == "native" and self.config.noise_coupling == "none"

    def action_noise_generator(self, seed, device):
        if self._is_uncoupled_native:
            return torch.Generator(device=device).manual_seed(int(seed))
        key = (int(seed), torch.device(device))
        if self._noise_key != key:
            self._noise_generator = torch.Generator(device=device).manual_seed(int(seed))
            self._noise_key = key
        return self._noise_generator

    def detach_history(self, result):
        return History(result.video[:0].detach().clone(), result.action.detach().clone())

    def _sequential_euler(self, op, zv, za):
        videos, actions = [zv], [za]
        for k in range(self.config.steps):
            vp, ap, _ = op.full(videos[-1], actions[-1], torch.tensor([k], device=za.device))
            v = videos[-1] + vp * (op.sigmas_v[k + 1] - op.sigmas_v[k]).item()
            a = actions[-1] + ap * (op.sigmas_a[k + 1] - op.sigmas_a[k]).item()
            if op.ref is not None:
                v = torch.cat((op.ref, v[:, :, op.ref.shape[2] :]), dim=2)
            if op.inactive is not None:
                a[..., op.inactive] = (
                    za[..., op.inactive] * (op.sigmas_a[k + 1] / op.sigmas_a[0]).item()
                )
            videos.append(v)
            actions.append(a)
        return History(torch.stack(videos).float(), torch.stack(actions).float())

    def sequential(self, op, zv, za):
        if self.config.method == "oneflow":
            dtype = getattr(torch, self.config.accumulation_dtype)
            op = _AccumulatedStages(op, dtype)
            zv, za = zv.to(dtype), za.to(dtype)
        return self._sequential_euler(op, zv, za)

    def refine(self, op, zv, za, history):
        cfg = self.config
        if cfg.method == "native":
            if cfg.noise_coupling == "none":
                return self.sequential(op, zv, za), None
            noise = couple_noise(
                history.action[0], za, cfg.advance, cfg.active_horizon, dtype=torch.float32
            )
            if op.inactive is not None:
                noise[..., op.inactive] = za.float()[..., op.inactive]
            return self.sequential(op, zv, noise.to(za.dtype)), None
        dtype = getattr(torch, cfg.accumulation_dtype)
        actions = align_trajectory(
            history.action,
            za,
            op.sigmas_a,
            cfg.advance,
            cfg.active_horizon,
            dtype=dtype,
            check_remaining=False,
        )
        vref = torch.zeros_like(zv) if op.ref is None else op.ref.expand_as(zv)
        sv = (op.sigmas_v.reshape(-1, 1, 1, 1, 1, 1) / op.sigmas_v[0]).float()
        videos = sv * zv.float()[None] + (1 - sv) * vref.float()[None]
        videos, actions = op.constrain(videos, actions, actions[0])
        actions = actions.to(dtype)
        vp, ap, _ = op.full(
            videos[:-1, 0], actions[:-1, 0], torch.arange(cfg.steps, device=za.device)
        )
        del vp
        updated = update_trajectory(
            self.scan,
            actions,
            ap[:, None],
            cfg.update,
            velocity_sign=-1,
            sigmas=op.sigmas_a,
        )
        _, updated = op.constrain(videos, updated, actions[0])
        return History(videos[:0], updated.to(dtype)), None

    def sample_first_frame(self, architecture, inputs, action_noise, schedule, inactive):
        from oneflow_policy.backends.openwam_first_frame import FirstFrameStages

        if action_noise.shape[0] != 1:
            raise ValueError("First-frame streaming inference requires batch size 1")
        op = FirstFrameStages(
            architecture,
            inputs,
            schedule,
            inactive,
            engine=self.engine,
        )
        cold = self.history is None
        run_sequential = cold or self._is_uncoupled_native
        op.retain_prefill = run_sequential and self.config.steps > 1
        if run_sequential:
            result = self.sequential(op, inputs["latents"], action_noise)
        else:
            result, _ = self.refine(op, inputs["latents"], action_noise, self.history)
        expected = (
            self.config.steps * op.depth if cold or self.config.method == "native" else op.depth
        )
        if len(op.block_calls) != expected or len(op.video_block_calls) != op.depth:
            raise RuntimeError("First-frame inference violated its model call budget")
        if self._is_uncoupled_native:
            self.history = None
        else:
            self.history = self.detach_history(result)
            self.history.action = self.history.action.to(
                getattr(torch, self.config.accumulation_dtype)
            )
        self.last_stats = dict(
            method=self.config.method,
            cold=cold,
            action_block_calls=len(op.block_calls),
            action_branch_work=sum(n for _, n in op.block_calls),
            video_prefill_block_calls=len(op.video_block_calls),
            video_prefill_branch_work=sum(n for _, n in op.video_block_calls),
            visual_conditioning="first_frame",
            action_context_kv_cached=op.engine is not None
            or op.action_context_projection_calls > 0,
            action_context_projection_calls=op.action_context_projection_calls,
            video_prefix_tokens=op.prefix_tokens if op.engine is not None else op.kv[0][0].shape[1],
            action_tokens=action_noise.shape[-2],
        )
        return inputs["latents"], result.action[-1].to(architecture.dtype)

    @torch.no_grad()
    def sample(self, architecture, inputs, action_noise, schedule, inactive=None):
        if self.engine is None and not self._env_checked:
            self._env_checked = True
            from oneflow_policy.infer import attach_from_environment

            attach_from_environment("openwam", architecture, self)
        if self.config.expected_model_dtype is not None:
            if architecture.dtype != getattr(torch, self.config.expected_model_dtype):
                raise ValueError("Loaded OpenWAM precision conflicts with configured model dtype")
        if (
            action_noise.shape[-2] != self.config.active_horizon
            or self.config.active_dim > action_noise.shape[-1]
        ):
            raise ValueError("OpenWAM action shape conflicts with configured horizon/dimensions")
        if inactive is not None and int((~inactive).sum()) != self.config.active_dim:
            raise ValueError("OpenWAM active action dimensions conflict with the checkpoint mask")
        self._validate_request_input(action_noise, inputs["latents"])
        grid = torch.as_tensor(schedule, dtype=torch.float64).cpu()
        descending_ok = (
            bool((grid[1:, 1] < grid[:-1, 1]).all()) and bool((grid[1:, 0] <= grid[:-1, 0]).all())
            if self.config.method == "oneflow"
            else bool((grid[1:] <= grid[:-1]).all())
        )
        if (
            grid.shape != (self.config.steps + 1, 2)
            or not torch.isfinite(grid).all()
            or not (grid[0] > 0).all()
            or not (grid[-1] == 0).all()
            or not descending_ok
        ):
            raise ValueError("Expected finite descending joint sigma schedules ending at zero")
        signature = (
            tuple(action_noise.shape),
            action_noise.dtype,
            action_noise.device,
            tuple(inputs["latents"].shape),
            inputs["latents"].dtype,
            inputs["latents"].device,
            tuple(map(tuple, grid.tolist())),
            None if inactive is None else tuple(inactive.tolist()),
        )
        names = ("history", "signature", "scan", "_noise_generator", "_noise_key", "last_stats")
        saved = [getattr(self, name) for name in names]
        try:
            if signature != self.signature:
                generator, key = self._noise_generator, self._noise_key
                self.reset()
                self._noise_generator, self._noise_key = generator, key
                self.signature = signature
                if self.config.method == "oneflow":
                    self.scan = AffineScan(
                        grid[:, 1] / architecture.action_scheduler.num_train_timesteps,
                        dtype=getattr(torch, self.config.accumulation_dtype),
                    )
            result = self.sample_first_frame(architecture, inputs, action_noise, schedule, inactive)
            if self.history is not None:
                self._validate_request_output(*result, self.history.action)
            else:
                self._validate_request_output(*result)
            return tuple(x.clone() for x in result)
        except BaseException:
            for name, value in zip(names, saved):
                setattr(self, name, value)
            raise


def attach_policy(model, config: BackendConfig) -> OneFlowDenoiser:
    """Attach OneFlow transactionally to an unmodified upstream OpenWAM model.

    Wraps ``model.generate`` preserving the upstream OpenWAM signature and
    defaults without modifying upstream OpenWAM files. Call :func:`detach_policy`
    to remove the attached sampler and restore the original ``model.generate``.
    """
    if hasattr(model, "_oneflow_sampler"):
        raise ValueError("OpenWAM sampler is already attached")
    sampler = OneFlowDenoiser(config).eval()
    had_override = "generate" in model.__dict__
    original_dict_generate = model.__dict__.get("generate")

    def restore():
        if had_override:
            model.generate = original_dict_generate
        else:
            model.__dict__.pop("generate", None)
        if hasattr(model, "_oneflow_sampler"):
            delattr(model, "_oneflow_sampler")
        model.__dict__.pop("_oneflow_restore", None)

    @torch.no_grad()
    def generate(
        self,
        schedule,
        prompt="",
        vace_video=None,
        first_frame_image=None,
        input_video_latents=None,
        num_frames=49,
        action_num_frames=None,
        height=384,
        width=320,
        seed=42,
        num_inference_steps=50,
        shift=5.0,
        tiled=True,
        vace_cache=None,
        prompt_embed_cache=None,
        decode_video=True,
        profile=False,
        proprio=None,
        dit_cache=None,
        cfg_scale=1.0,
        cfg_merge=False,
        active_action_mask=None,
        **extra_pipeline_inputs,
    ):
        del profile
        if dit_cache is not None or float(cfg_scale) != 1.0:
            raise ValueError("OneFlow OpenWAM requires dit_cache=None and cfg_scale=1.0")
        if decode_video:
            raise ValueError("Isolated first_frame OpenWAM requires decode_video=False")
        self.eval()
        vb = self.video_backbone
        device, dtype = self.device, self.dtype
        action_frames = int(action_num_frames if action_num_frames is not None else num_frames)
        inputs_shared = vb.preprocess_input_for_inference(
            prompt=prompt,
            vace_video=vace_video,
            first_frame_image=first_frame_image,
            num_frames=num_frames,
            height=height,
            width=width,
            seed=seed,
            num_inference_steps=num_inference_steps,
            shift=shift,
            tiled=tiled,
            vace_cache=vace_cache,
            prompt_embed_cache=prompt_embed_cache,
            cfg_scale=cfg_scale,
            cfg_merge=cfg_merge,
        )
        if input_video_latents is not None:
            inputs_shared["latents"] = input_video_latents
        for key, value in extra_pipeline_inputs.items():
            if value is not None:
                inputs_shared[key] = value
        ref_latents = inputs_shared.get("first_frame_latents")
        if ref_latents is not None:
            latents = inputs_shared["latents"].clone()
            latents[:, :, : ref_latents.shape[2]] = ref_latents
            inputs_shared["latents"] = latents
        if getattr(self, "uses_proprioception", False):
            if proprio is None:
                raise ValueError("use_proprioception=True requires `proprio` during generation.")
            inputs_shared["proprio"] = proprio.to(device=device, dtype=dtype)
        saved_gen = sampler._noise_generator
        saved_key = sampler._noise_key
        saved_gen_state = None if saved_gen is None else saved_gen.get_state()
        saved_history = sampler.history
        saved_signature = sampler.signature
        saved_scan = sampler.scan
        saved_stats = sampler.last_stats
        try:
            gen = sampler.action_noise_generator(seed, device)
            action_latents = torch.randn(
                1,
                action_frames - 1,
                self.action_dim,
                device=device,
                dtype=dtype,
                generator=gen,
            )
            inactive_dims = self._resolve_inactive_action_dims(active_action_mask, device)
            inputs_shared["latents"], action_latents = sampler.sample(
                self, inputs_shared, action_latents, schedule, inactive_dims
            )
            actions = action_latents.squeeze(0).float().cpu().numpy()
            normalizer = getattr(self, "normalizer", None)
            if normalizer is not None:
                actions = normalizer.unnormalize(actions)
            return {"video": None, "actions": actions}
        except BaseException:
            sampler._noise_generator = saved_gen
            sampler._noise_key = saved_key
            if saved_gen is not None and saved_gen_state is not None:
                saved_gen.set_state(saved_gen_state)
            sampler.history = saved_history
            sampler.signature = saved_signature
            sampler.scan = saved_scan
            sampler.last_stats = saved_stats
            raise

    model.generate = MethodType(generate, model)
    model._oneflow_sampler = sampler
    model._oneflow_restore = restore
    sampler._env_checked = True
    try:
        from oneflow_policy.infer import attach_from_environment

        attach_from_environment("openwam", model, sampler)
    except BaseException:
        restore()
        raise
    return sampler


def detach_policy(model):
    """Remove an attached OneFlow OpenWAM sampler and restore native ``model.generate``."""
    owner = getattr(model, "_oneflow_infer", None)
    if owner is not None:
        owner.close()
    restore = getattr(model, "_oneflow_restore", None)
    if restore is not None:
        restore()
    elif hasattr(model, "_oneflow_sampler"):
        delattr(model, "_oneflow_sampler")
