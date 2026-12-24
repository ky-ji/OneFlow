"""Capture current-image prefill and the shared OneFlow warm update together."""

from types import SimpleNamespace

import torch

from oneflow_policy.backends.xiaomi_model import Context, native_noise
from oneflow_policy.core.state import tensor_signature
from oneflow_policy.infer.common.pure import PureGraphForward
from oneflow_policy.infer.xiaomi.operators import OperatorAdapter


class PipelineAdapter(OperatorAdapter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pipeline_key = self.pipeline = None

    @torch.no_grad()
    def __call__(self, state, action_mask, **kwargs):
        sampler, model, cfg = self.sampler, self.model, self.config
        if model.training:
            raise ValueError("Xiaomi operator execution requires eval mode")
        if state.shape != (1, 1, 32) or action_mask.shape != (1, cfg.active_horizon, 32):
            raise ValueError("Invalid Xiaomi state or action mask shape")
        if sampler.history is None or sampler.signature != tensor_signature(action_mask):
            return super().__call__(state, action_mask, **kwargs)
        metadata = kwargs.get("_oneflow_metadata")
        if metadata is None:
            metadata = tuple(
                (tuple(kwargs[name].shape), kwargs[name].detach().cpu().numpy().tobytes())
                for name in ("input_ids", "attention_mask", "image_grid_thw")
            )
        key = (metadata, cfg, tuple(kwargs["pixel_values"].shape), state.dtype, state.device)
        if key != self.pipeline_key:
            self.pipeline_key = self.pipeline = None
            with torch.random.fork_rng(devices=[state.device]):
                noise, context = self.prepare(state, action_mask, **kwargs)
                times = torch.ones((cfg.steps, 1, 1), device=state.device, dtype=action_mask.dtype)
                times = (
                    times * torch.arange(cfg.steps, device=state.device).view(-1, 1, 1) / cfg.steps
                )
                # Let the outer graph warmup compile the actual shared-KV
                # strides. An inner graph would first clone expanded inputs.
                self.velocity_engine.prepare(times)
                prefill = self.backbone.executor.forward
                velocity = self.velocity_engine.executor.forward
                sampler.scan.tensors(noise)

                def forward(pixel_values, input_ids, state, action_mask, history, noise):
                    caches = prefill(pixel_values, input_ids)
                    current = Context(
                        action_mask,
                        model.state_projector(state),
                        context.position_embeds,
                        caches,
                        context.attn_mask,
                    )
                    checks = []

                    def evaluate(actions, time):
                        result = velocity(actions, current.expanded(len(actions)))
                        checks.append(torch.isfinite(result).all())
                        return result

                    nodes = sampler.warm_update(history, noise, evaluate, check_finite=False)
                    finite = (
                        torch.isfinite(nodes).all()
                        & torch.isfinite(noise).all()
                        & torch.isfinite(state).all()
                        & torch.isfinite(action_mask).all()
                        & checks[0]
                    )
                    return nodes, finite

                self.pipeline = PureGraphForward(forward, direct_replay=True)
                self.pipeline_key = key
        noise = native_noise(action_mask, kwargs["seed"])
        nodes, finite = self.pipeline.borrow(
            pixel_values=kwargs["pixel_values"],
            input_ids=kwargs["input_ids"],
            state=state,
            action_mask=action_mask,
            # Cold Euler stores BF16 nodes; warm scans store FP32 nodes.
            # Alignment already promotes both to the scan dtype. Normalize at
            # the graph boundary so a reset cannot force a dtype recapture.
            history=sampler.history.to(sampler.scan.tensors(noise)[0].dtype),
            noise=noise,
        )
        action = sampler.commit(nodes, noise, warm=True, calls=1, rows=cfg.steps, finite=finite)
        return SimpleNamespace(actions=action)
