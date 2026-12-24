# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The FastWAM Authors.
# Modified by OneFlow Authors for self-contained OneFlow integration.
"""Self-contained Fast-WAM action boundary using the shared OneFlow core.

Works directly with an unmodified upstream Fast-WAM model via
:func:`attach_policy` and :func:`detach_policy`.
"""

from dataclasses import dataclass
from types import MethodType

import torch

from oneflow_policy.backends.registry import validate_fastwam_fields
from oneflow_policy.core.alignment import align_trajectory, couple_noise
from oneflow_policy.core.scan import AffineScan
from oneflow_policy.core.state import require_finite, tensor_signature
from oneflow_policy.samplers.oneflow import update_trajectory


def action_sigma_grid(times, deltas, scheduler, *, protocol="native_delta"):
    if protocol == "robotwin50":
        return torch.cat((times.float() / scheduler.num_train_timesteps, times.new_zeros(1)))
    if protocol != "native_delta":
        raise ValueError("Unknown Fast-WAM numerical protocol")
    if times.dtype == torch.bfloat16:
        # The official scheduler rounds timesteps and Euler deltas separately.
        # Derive sigmas from the actual deltas so FP32 accumulation matches the
        # scheduler steps without inventing different step lengths.
        return torch.cat((-deltas.float().flip(0).cumsum(0).flip(0), deltas.new_zeros(1).float()))
    return torch.cat((times.float() / scheduler.num_train_timesteps, times.new_zeros(1)))


@dataclass(frozen=True)
class BackendConfig:
    steps: int = 10
    method: str = "oneflow"
    update: str | None = "affine"
    noise_coupling: str = "shift"
    route: str = "oneflow"
    advance: int = 8
    active_horizon: int = 32
    active_dim: int = 14
    expected_model_dtype: str = "float32"
    accumulation_dtype: str = "float32"
    protocol: str = "native_delta"

    def __post_init__(self):
        if (
            self.method not in ("native", "oneflow")
            or type(self.steps) is not int
            or self.steps < 1
        ):
            raise ValueError("Fast-WAM requires a positive integer step count")
        if self.method == "oneflow" and (self.steps < 2 or self.update != "affine"):
            raise ValueError("Fast-WAM OneFlow requires steps >= 2 and update='affine'")
        if self.noise_coupling not in ("none", "shift") or (
            self.method == "oneflow" and self.noise_coupling != "shift"
        ):
            raise ValueError("Invalid Fast-WAM noise coupling")
        validate_fastwam_fields(
            method=self.method,
            noise_coupling=self.noise_coupling,
            active_horizon=self.active_horizon,
            active_dim=self.active_dim,
            advance=self.advance,
            model_dtype=self.expected_model_dtype,
            accumulation_dtype=self.accumulation_dtype,
            protocol=self.protocol,
        )


class StreamingSampler:
    def __init__(self, config: BackendConfig):
        self.config = config
        self.history = None
        self.signature = None
        self.last_metrics = {}
        self.engine = None
        self._env_checked = False
        self._scan_cache = {}
        self._noise_generator = None
        self._noise_key = None

    def reset(self):
        self.history = None
        self.signature = None
        self._noise_generator = None
        self._noise_key = None

    def action_noise_generator(self, seed, device):
        """Return a per-episode generator so fixed-seed callers draw fresh tail noise."""
        if seed is None:
            return None
        if self.config.method == "native" and self.config.noise_coupling == "none":
            return torch.Generator(device=device).manual_seed(int(seed))
        key = (int(seed), torch.device(device))
        if self._noise_key != key:
            self._noise_generator = torch.Generator(device=device).manual_seed(int(seed))
            self._noise_key = key
        return self._noise_generator

    @property
    def action_dtype(self):
        if self.config.method == "native" or self.config.protocol == "robotwin50":
            return getattr(torch, self.config.expected_model_dtype)
        return getattr(torch, self.config.accumulation_dtype)

    @property
    def scan_dtype(self):
        return (
            self.action_dtype
            if self.config.method == "native"
            else getattr(torch, self.config.accumulation_dtype)
        )

    @staticmethod
    def sequential(noise, times, deltas, velocity, scheduler):
        nodes = [noise]
        for t, delta in zip(times, deltas):
            v = velocity(nodes[-1], t.expand(len(noise)))
            nodes.append(scheduler.step(v, delta, nodes[-1]))
        return torch.stack(nodes)

    def _get_scan(self, sigmas, times, deltas):
        key = (
            tuple(times.detach().cpu().tolist()),
            tuple(deltas.detach().cpu().tolist()),
            self.scan_dtype,
        )
        scan = self._scan_cache.get(key)
        if scan is None:
            scan = AffineScan(sigmas, dtype=self.scan_dtype)
            self._scan_cache[key] = scan
        return scan, key

    @torch.no_grad()
    def sample(self, noise, times, deltas, velocity, scheduler):
        c = self.config
        dtype = self.action_dtype
        if noise.shape != (1, c.active_horizon, c.active_dim) or noise.dtype != dtype:
            raise ValueError(f"Expected {dtype} [1,32,14] Fast-WAM action source")
        if len(times) != c.steps or deltas.shape != times.shape:
            raise ValueError("Fast-WAM inference schedule/config mismatch")
        require_finite(noise, times, deltas)
        sigmas = action_sigma_grid(times, deltas, scheduler, protocol=c.protocol)
        tolerance = torch.finfo(torch.bfloat16).eps if times.dtype == torch.bfloat16 else 1e-7
        if not torch.allclose(sigmas[1:] - sigmas[:-1], deltas.float(), atol=tolerance, rtol=1e-6):
            raise ValueError("Fast-WAM scheduler deltas disagree with its sigma grid")
        scan, schedule_key = self._get_scan(sigmas, times, deltas)
        signature = (tensor_signature(noise), schedule_key[0], schedule_key[1])
        warm = self.history is not None and self.signature == signature
        calls = 0
        rows = 0

        def accumulated_velocity(actions, timestep):
            result = velocity(actions, timestep)
            if result.shape != actions.shape:
                raise ValueError("Fast-WAM velocity/action shapes disagree")
            result = result.to(dtype)
            require_finite(result)
            return result

        def counted(actions, timestep):
            nonlocal calls, rows
            calls += 1
            rows += len(actions)
            return accumulated_velocity(actions, timestep)

        if not warm or c.noise_coupling == "none":
            nodes = self.sequential(noise, times, deltas, counted, scheduler)
        elif c.method == "native":
            source = couple_noise(
                self.history[0], noise, c.advance, c.active_horizon, dtype=self.action_dtype
            )
            nodes = self.sequential(source, times, deltas, counted, scheduler)
        else:
            remaining, _, _ = scan.tensors(noise)
            candidates = align_trajectory(
                self.history,
                noise,
                remaining,
                c.advance,
                c.active_horizon,
                dtype=self.scan_dtype,
                check_remaining=False,
            )
            velocities = counted(candidates[:-1].flatten(0, 1), times).unsqueeze(1)
            nodes = update_trajectory(scan, candidates, velocities, "affine", velocity_sign=-1)
        require_finite(nodes)
        self.history = nodes.detach().clone() if c.noise_coupling == "shift" else None
        self.signature = signature
        self.last_metrics = dict(cold=not warm, action_forward_calls=calls, action_rows=rows)
        return nodes[-1]

    def denoise(self, model, noise, times, deltas, context, context_mask, keys, values, mask):
        expected_dtype = getattr(torch, self.config.expected_model_dtype)
        if getattr(model, "torch_dtype", expected_dtype) != expected_dtype:
            raise ValueError("Loaded Fast-WAM precision conflicts with expected_model_dtype")
        if self.engine is None and not self._env_checked:
            self._env_checked = True
            from oneflow_policy.infer import attach_from_environment

            attach_from_environment("fastwam", model, self)

        def velocity(actions, timestep):
            batch = len(actions)
            if self.engine is not None and callable(self.engine):
                return self.engine(
                    actions=actions.to(model.torch_dtype),
                    times=timestep.to(model.torch_dtype),
                    context=context,
                    context_mask=context_mask,
                    keys=keys,
                    values=values,
                    mask=mask,
                )
            return model._denoise_action_with_video_cache(
                latents_action=actions.to(model.torch_dtype),
                timestep_action=timestep.to(model.torch_dtype),
                context=context.expand(batch, -1, -1),
                context_mask=context_mask.expand(batch, -1),
                video_cache_k=[k.expand(batch, *k.shape[1:]) for k in keys],
                video_cache_v=[v.expand(batch, *v.shape[1:]) for v in values],
                action_attention_mask=mask,
            )

        return self.sample(
            noise.to(self.action_dtype), times, deltas, velocity, model.infer_action_scheduler
        )


def attach_policy(model, config: BackendConfig) -> StreamingSampler:
    """Attach OneFlow transactionally to an unmodified upstream Fast-WAM model.

    Wraps ``model.infer_action`` so eager OneFlow executes through the shared
    rolling pipeline without modifying upstream Fast-WAM source files. When
    paired with :class:`oneflow_policy.infer.Infer`, toggling acceleration off
    restores this eager OneFlow wrapper rather than reverting to native multi-step.
    Call :func:`detach_policy` to restore the original upstream ``infer_action``.
    """
    if hasattr(model, "_oneflow_sampler"):
        raise ValueError("Fast-WAM sampler is already attached")
    sampler = StreamingSampler(config)
    had_override = "infer_action" in model.__dict__
    original_dict_infer = model.__dict__.get("infer_action")

    def restore():
        if had_override:
            model.infer_action = original_dict_infer
        else:
            model.__dict__.pop("infer_action", None)
        if hasattr(model, "_oneflow_sampler"):
            delattr(model, "_oneflow_sampler")
        model.__dict__.pop("_oneflow_restore", None)

    @torch.no_grad()
    def infer_action(
        self,
        prompt,
        input_image,
        action_horizon,
        proprio=None,
        context=None,
        context_mask=None,
        negative_prompt=None,
        text_cfg_scale=1.0,
        num_inference_steps=20,
        sigma_shift=None,
        seed=None,
        rand_device="cpu",
        tiled=False,
        compile_action_infer=False,
    ):
        del negative_prompt
        if float(text_cfg_scale) != 1.0:
            raise ValueError("OneFlow Fast-WAM requires text_cfg_scale=1.0")
        if compile_action_infer:
            raise ValueError("OneFlow Fast-WAM requires compile_action_infer=False")
        self.eval()
        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError(
                "`infer_action` requires `video_attention_mask_mode='first_frame_causal'`."
            )
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"`input_image` must be multiples of 16, got HxW=({height},{width})")
        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt == use_context:
            raise ValueError("Provide either `prompt` or both `context` and `context_mask`.")
        if use_context and (context is None or context_mask is None):
            raise ValueError("`context` and `context_mask` must both be provided.")
        if proprio is not None:
            if getattr(self, "proprio_dim", None) is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None`.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif not (proprio.ndim == 2 and proprio.shape[0] == 1):
                raise ValueError(f"`proprio` must be [D] or [1,D], got {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(
                    f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
                )
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)
        saved_gen = sampler._noise_generator
        saved_key = sampler._noise_key
        saved_gen_state = None if saved_gen is None else saved_gen.get_state()
        saved_history = sampler.history
        saved_signature = sampler.signature
        saved_metrics = sampler.last_metrics
        try:
            generator = sampler.action_noise_generator(seed, rand_device)
            latents_action = torch.randn(
                (1, action_horizon, self.action_expert.action_dim),
                generator=generator,
                device=rand_device,
                dtype=torch.float32,
            ).to(device=self.device, dtype=self.torch_dtype)
            input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
            first_frame_latents = self._encode_input_image_latents_tensor(
                input_image=input_image, tiled=tiled
            )
            fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))
            if use_prompt:
                context, context_mask = self.encode_prompt(prompt)
            else:
                if context.ndim == 2:
                    context = context.unsqueeze(0)
                if context_mask.ndim == 1:
                    context_mask = context_mask.unsqueeze(0)
                context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
                context_mask = context_mask.to(
                    device=self.device, dtype=torch.bool, non_blocking=True
                )
            if proprio is not None:
                context, context_mask = self._append_proprio_to_context(
                    context=context, context_mask=context_mask, proprio=proprio
                )
            timestep_video = torch.zeros(
                (first_frame_latents.shape[0],),
                dtype=first_frame_latents.dtype,
                device=self.device,
            )
            (
                video_tokens,
                _t_video,
                video_t_mod,
                video_context,
                video_context_mask,
                video_freqs,
                _f_video,
                _h_video,
                _w_video,
                tokens_per_frame,
            ) = self.video_expert.prepare(
                x=first_frame_latents,
                timestep=timestep_video,
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=fuse_flag,
            )
            video_seq_len = int(video_tokens.shape[1])
            attention_mask = self._build_mot_attention_mask(
                video_seq_len=video_seq_len,
                action_seq_len=latents_action.shape[1],
                video_tokens_per_frame=tokens_per_frame,
                device=video_tokens.device,
            )
            video_cache_k, video_cache_v = self.mot.prefill_video_cache_tensor(
                video_tokens=video_tokens,
                video_freqs=video_freqs,
                video_t_mod=video_t_mod,
                video_context=video_context,
                video_context_mask=video_context_mask,
                video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
            )
            infer_timesteps_action, infer_deltas_action = (
                self.infer_action_scheduler.build_inference_schedule(
                    num_inference_steps=num_inference_steps,
                    device=self.device,
                    dtype=latents_action.dtype,
                    shift_override=sigma_shift,
                )
            )
            latents_action = sampler.denoise(
                self,
                latents_action,
                infer_timesteps_action,
                infer_deltas_action,
                context,
                context_mask,
                video_cache_k,
                video_cache_v,
                attention_mask[video_seq_len:, :],
            )
            return {"action": latents_action[0].detach().to(device="cpu", dtype=torch.float32)}
        except BaseException:
            sampler._noise_generator = saved_gen
            sampler._noise_key = saved_key
            if saved_gen is not None and saved_gen_state is not None:
                saved_gen.set_state(saved_gen_state)
            sampler.history = saved_history
            sampler.signature = saved_signature
            sampler.last_metrics = saved_metrics
            raise

    model.infer_action = MethodType(infer_action, model)
    model._oneflow_sampler = sampler
    model._oneflow_restore = restore
    sampler._env_checked = True
    try:
        from oneflow_policy.infer import attach_from_environment

        attach_from_environment("fastwam", model, sampler)
    except BaseException:
        restore()
        raise
    return sampler


def detach_policy(model):
    """Remove an attached OneFlow Fast-WAM sampler and restore native ``model.infer_action``."""
    owner = getattr(model, "_oneflow_infer", None)
    if owner is not None:
        owner.close()
    restore = getattr(model, "_oneflow_restore", None)
    if restore is not None:
        restore()
    elif hasattr(model, "_oneflow_sampler"):
        delattr(model, "_oneflow_sampler")
