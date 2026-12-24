"""Single-device RGB/state request graphs using the shared OneFlow algorithm."""

import threading
import copy

import torch
from torch.utils._pytree import tree_flatten

from oneflow_policy.core.alignment import align_trajectory
from oneflow_policy.core.state import ActionState, tensor_signature, require_finite
from oneflow_policy.infer.common.execution import GraphForward
from oneflow_policy.infer.common.wan_execution import NativeGuard
from oneflow_policy.samplers.oneflow import update_trajectory


class MFPDeepEngine:
    """Capture encoder, alignment, velocity and scan; commit only finite results.

    Registered graph RNG uses the caller's exact Gaussian stream; setup restores
    its state before replay. Cold requests and mixed resets retain native control flow. No visual
    features or history-dependent values are reused across requests.
    """

    def __init__(
        self,
        flow_map,
        sampler,
        *,
        tune=False,
        capture_rng=False,
        batch_copy=False,
        host_packet=False,
        precision=None,
        compile_advance=True,
        fuse_visual=False,
    ):
        self.flow_map, self.sampler = flow_map, sampler
        self.encoder = sampler.encoder
        self.config = self._config()
        if sampler.method != "oneflow":
            raise ValueError("MFP request graphs require OneFlow")
        if any(m.training for root in (flow_map, self.encoder) for m in root.modules()):
            raise ValueError("MFP request graphs require eval mode")
        self.guard = NativeGuard((flow_map, self.encoder), fast=tune)
        for module in self.guard.modules:
            for key in (
                "num_groups",
                "stride",
                "padding",
                "dilation",
                "groups",
                "padding_mode",
                "kernel_size",
                "ceil_mode",
                "inplace",
                "negative_slope",
                "p",
                "crop_height",
                "crop_width",
                "num_crops",
                "pos_enc",
                "use_seq",
                "keep_horizon_dims",
                "share_rgb_model",
                "rgb_keys",
                "low_dim_keys",
                "key_shape_map",
                "disable_time_embedding",
                "To",
                "emb_dim",
            ):
                if hasattr(module, key):
                    self.guard.scalars.append((module, key, copy.deepcopy(getattr(module, key))))
        if self.guard.fast is not None:
            self.guard.fast.bind_structure(self.guard.modules, self.guard.scalars)
        self.velocity_module = None
        self.host_decode = None
        self.host_packet = host_packet
        self.precision = precision
        self.fused_visual = False
        native_rgb = (
            type(sampler.encoder).__name__ == "MultiImageObsEncoder"
            and not sampler.encoder.share_rgb_model
        )
        native_state = type(sampler.encoder).__name__ == "MLPEncoder"
        if precision is not None:
            if (
                precision not in ("float16", "bfloat16")
                or not tune
                or not (native_rgb or native_state)
            ):
                raise ValueError("Reduced precision requires a tuned native RGB/State MLP engine")
            from oneflow_policy.infer.mfp.precision import State, Visual, velocity
            from oneflow_policy.infer.mfp.resnet import supported

            dtype = getattr(torch, precision)
            self.fused_visual = native_rgb and fuse_visual and supported(sampler.encoder)
            self.encoder = (
                State(sampler.encoder, dtype)
                if native_state
                else Visual(sampler.encoder, dtype, fused=self.fused_visual)
            )
            self.velocity_module = velocity(flow_map, dtype)
        else:
            if tune and type(getattr(flow_map, "net", None)).__name__ == "MLP":
                from oneflow_policy.infer.mfp.ops import MFPVelocity

                self.velocity_module = MFPVelocity(flow_map)
            if tune and native_rgb:
                from oneflow_policy.infer.mfp.rgb import ParallelRGB

                self.encoder = ParallelRGB(sampler.encoder)
        if tune and (native_rgb or native_state):
            from oneflow_policy.infer.mfp.host import decoder

            self.host_decode = decoder()
        if compile_advance and tune and self.velocity_module is not None:
            self._advance = torch.compile(
                self._advance,
                fullgraph=True,
                options={"max_autotune": True, "triton.cudagraphs": False},
            )
        self.raw_calls = 0
        self.preparer = None
        self.prepare_context = None
        self.decoded_packet = None
        self.batch_copy = batch_copy
        self.capture_rng = capture_rng
        self.rng_generator = None
        self.warm_graph = GraphForward(self._warm, batch_copy=batch_copy)
        self.velocity_graph = GraphForward(self._velocity)
        self.lock = threading.RLock()
        self.last_state = None
        self.last_valid_version = None
        self.closed = False
        self.last_stats = {}
        self.operator_design = dict(
            fusion="current encoder + shared alignment/scan + velocity request graph",
            observation_type="state" if native_state else "rgb" if native_rgb else "other",
            mode={"float16": "model_deep_fp16", "bfloat16": "model_deep_bf16"}.get(
                precision, "model_deep_tuned" if tune else "model_deep"
            ),
            checkpoint_precision="float32",
            operator_precision=precision or "float32",
            solver_precision="float32",
            fused_visual=self.fused_visual,
            parallel_cameras=native_rgb and self.encoder is not sampler.encoder,
        )

    def _config(self):
        s = self.sampler
        return (
            s.steps,
            s.horizon,
            s.advance,
            s.method,
            s.update,
            s.noise_coupling,
            s.tail_noise,
            s.tail_state_init,
            id(s.scan),
            id(s.flow_map),
            id(s.encoder),
        )

    def _check(self):
        if self.closed:
            raise RuntimeError("MFP engine is closed")
        if self._config() != self.config:
            raise RuntimeError("MFP sampler changed; rebuild the engine")
        self.guard.check()

    def encode(self, obs, mask=None):
        with self.lock:
            self._check()
            return self.encoder(obs, mask)

    def _velocity(self, actions, times, conditioning):
        if self.velocity_module is not None:
            return self.velocity_module(actions, times, conditioning)
        return self.flow_map.get_velocity(times, actions, conditioning)

    def __call__(self, **kwargs):
        with self.lock:
            self._check()
            return self.velocity_graph(**kwargs)

    def _warm_rng(self, noise, obs, previous):
        fresh = noise.clone()
        fresh[:, -self.sampler.advance :, :] = torch.randn(
            (len(noise), self.sampler.advance, noise.shape[-1]),
            device=noise.device,
            dtype=noise.dtype,
            generator=self.rng_generator,
        )
        result = self._warm(noise, fresh, obs, previous)
        if self.host_packet:
            return result
        trajectory, finite, conditioning_finite = result
        return trajectory, finite, conditioning_finite, torch.isfinite(noise).all()

    def _warm(self, noise, fresh, obs, previous):
        conditioning = self.encoder(obs, None)
        return self._advance(noise, fresh, obs, previous, conditioning)

    def _advance(self, noise, fresh, obs, previous, conditioning):
        s = self.sampler
        remaining, _, _ = s.scan.tensors(previous)
        candidates = align_trajectory(
            previous,
            fresh,
            remaining,
            s.advance,
            s.horizon,
            tail_state_init=s.tail_state_init,
            check_remaining=False,
        )
        batch = len(noise)
        times = (
            torch.arange(s.steps, device=noise.device, dtype=torch.float32)
            .div(s.steps)
            .repeat_interleave(batch)
        )
        repeated = conditioning.repeat(s.steps, *([1] * (conditioning.ndim - 1)))
        velocities = self._velocity(candidates[:-1].flatten(0, 1), times, repeated).unflatten(
            0, (s.steps, batch)
        )
        updated = update_trajectory(s.scan, candidates, velocities, s.update, check_finite=False)
        # One host check covers all inputs/intermediates before state is committed.
        tensors = [noise, fresh, conditioning, candidates, velocities, updated]
        tensors.extend(x for x in tree_flatten(obs)[0] if isinstance(x, torch.Tensor))
        finite = torch.stack([torch.isfinite(x).all() for x in tensors]).all()
        conditioning_finite = torch.isfinite(conditioning).all()
        if self.host_packet:
            flags = torch.stack((finite, conditioning_finite, torch.isfinite(noise).all())).float()
            return updated, torch.cat((flags, updated[-1].flatten()))
        return updated, finite, conditioning_finite

    @torch.no_grad()
    def sample(self, noise, obs, *, reset_mask=None, generator=None):
        with self.lock:
            self._check()
            s, state = self.sampler, self.sampler.state
            signature = tensor_signature(noise)
            if reset_mask is not None or state is None or state.signature != signature:
                return NotImplemented
            if (
                state is not self.last_state
                or state.valid.is_inference()
                or state.valid._version != self.last_valid_version
            ) and not bool(state.valid.all()):
                return NotImplemented
            captured_rng = self.capture_rng and s.tail_noise == "gaussian" and s.advance > 0
            if not captured_rng:
                require_finite(noise)
            fresh = noise
            rng_state = None
            if s.tail_noise == "gaussian":
                rng_state = (
                    generator.get_state()
                    if generator is not None
                    else torch.cuda.get_rng_state(noise.device)
                )
                if captured_rng:
                    actual_generator = (
                        generator or torch.cuda.default_generators[noise.device.index]
                    )
                    if self.rng_generator is not actual_generator:
                        self.rng_generator = actual_generator
                        self.warm_graph = GraphForward(
                            self._warm_rng,
                            generators=(actual_generator,),
                            batch_copy=self.batch_copy,
                        )
                else:
                    fresh = noise.clone()
                    fresh[:, -s.advance :, :] = torch.randn(
                        (len(noise), s.advance, noise.shape[-1]),
                        device=noise.device,
                        dtype=noise.dtype,
                        generator=generator,
                    )
            if captured_rng:
                result = self.warm_graph(noise=noise, obs=obs, previous=state.trajectory)
            else:
                result = self.warm_graph(
                    noise=noise, fresh=fresh, obs=obs, previous=state.trajectory
                )
            if self.host_packet:
                trajectory, packet = result
                packet = packet.cpu().numpy()
                finite, conditioning_finite, noise_finite = packet[:3]
            elif captured_rng:
                trajectory, finite, conditioning_finite, noise_finite = result
            else:
                trajectory, finite, conditioning_finite = result
                noise_finite = True
            valid = bool(finite)
            if not valid and (not bool(noise_finite) or not bool(conditioning_finite)):
                # Native sampler validates its encoder before drawing a fresh tail.
                if rng_state is not None:
                    if generator is None:
                        torch.cuda.set_rng_state(rng_state, noise.device)
                    else:
                        generator.set_state(rng_state)
                raise ValueError("Nonfinite sampler input or model output; state not committed")
            s.calls += 1
            s.rows += s.steps * len(noise)
            if not valid:
                raise ValueError("Nonfinite sampler input or model output; state not committed")
            # GraphForward returns owned tensors; future replays cannot overwrite them.
            # Versioned validity/output buffers remain safe under an outer inference_mode.
            with torch.inference_mode(False):
                validity = torch.ones_like(state.valid)
                action = trajectory[-1].clone()
            s.state = self.last_state = ActionState(trajectory, validity, signature)
            self.last_valid_version = s.state.valid._version
            self.last_stats = dict(
                captures=self.warm_graph.captures,
                replays=self.warm_graph.replays,
                rows=s.steps * len(noise),
                devices_used=1,
            )
            self.decoded_packet = (
                (action, action._version, packet[3:]) if self.host_packet else None
            )
            return action

    def close(self):
        with self.lock:
            self.warm_graph.clear()
            self.velocity_graph.clear()
            self.last_state = None
            self.decoded_packet = None
            self.preparer = self.prepare_context = None
            self.closed = True

    def decode(self, normalized, context):
        """Optional native RGB adapter boundary; unsupported conventions stay native."""
        normalizer = context.dataset.normalizer["action"]
        task = getattr(context, "native_config", None)
        if (
            self.host_decode is None
            or context.profile.family != "robomimic"
            or type(normalizer).__name__ != "MinMaxNormalizer"
            or task is None
            or not task.task.abs_action
            or task.task.action_type != "delta"
            or normalized.shape[-1] not in (10, 20)
        ):
            return context.decode(normalized)
        values = None
        if self.decoded_packet is not None:
            original, version, packet = self.decoded_packet
            offset = (normalized.data_ptr() - original.data_ptr()) // original.element_size()
            if (
                original._version == version
                and normalized.dtype == original.dtype
                and normalized.device == original.device
                and normalized.is_contiguous()
                and normalized.untyped_storage().data_ptr() == original.untyped_storage().data_ptr()
                and 0 <= offset <= original.numel() - normalized.numel()
            ):
                values = packet[offset : offset + normalized.numel()].reshape(normalized.shape)
        if values is None:
            values = normalized.contiguous().cpu().numpy()
        return self.host_decode(values, normalizer.range, normalizer.min)

    def predict_raw(self, noise, observation, context, *, generator=None):
        """Serialize staging, sampling and decoding; reusable inputs never escape."""
        from oneflow_policy.infer.mfp.observation import PackedObservation

        with self.lock:
            if self.prepare_context is not context:
                self.preparer = PackedObservation(
                    context.native_config.task, context.dataset.normalizer["obs"], noise.device
                )
                self.prepare_context = context
                self.prepare_begin = context.native_config.task.obs_steps - 1
            normalized = self.preparer(
                observation, reuse=True, counters=getattr(context, "image_checks", None)
            )
            self.raw_calls += 1
            action = self.sampler.sample(noise, normalized, generator=generator)
            begin = self.prepare_begin
            return self.decode(action[:, begin : begin + self.sampler.advance], context)
