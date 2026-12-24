"""Capture the shared OpenWAM refine method without copying trajectory equations."""

import copy
import torch

from oneflow_policy.core.state import collect_finite_checks
from oneflow_policy.infer.common.shapes import ShapeGraphForward


class RefineGraph:
    def __init__(self, engine, sampler):
        self.engine, self.sampler = engine, sampler
        self.original = type(sampler).refine
        self.key = None
        self.template = self.history = self.result = self.metadata = None
        self.graph = ShapeGraphForward(self.forward, stages=lambda inputs: sampler.config.steps)

    def forward(self, zv, za, history, ref, context, mask, schedule, sigmas_v, sigmas_a):
        op = copy.copy(self.template)
        op.ref = ref
        op.condition = {**op.condition, "context": context, "context_mask": mask}
        op.schedule, op.sigmas_v, op.sigmas_a = schedule, sigmas_v, sigmas_a
        op.video_block_calls, op.block_calls, op.kv = [], [], []
        previous = copy.copy(self.history)
        previous.action = history
        saved = self.engine.joint_graph
        self.engine.joint_graph = lambda **kwargs: self.engine._joint(**kwargs)
        try:
            with collect_finite_checks() as checks:
                result, _ = self.original(self.sampler, op, zv, za, previous)
                flags = torch.stack(checks).all() if checks else za.new_ones((), dtype=torch.bool)
            self.result = result
            self.metadata = (op.video_block_calls, op.block_calls, op.kv, op.prefix_tokens)
            return result.video, result.action, flags
        finally:
            self.engine.joint_graph = saved

    def __call__(self, op, zv, za, history):
        cfg = self.sampler.config
        if (
            self.engine.closed
            or op.arch is not self.engine.architecture
            or cfg.method != "oneflow"
            or cfg.update != "affine"
            or cfg.visual_conditioning != "first_frame"
            or cfg.active_horizon != 32
            or op.inactive is not None
            or self.sampler.scan is None
        ):
            return self.original(self.sampler, op, zv, za, history)
        with self.engine.lock, self.engine.refinement_context(op, self.sampler):
            key = (
                cfg.steps,
                self.sampler.scan,
                self.engine.context_key,
                getattr(self.engine.full, "__func__", self.engine.full),
            )
            if key != self.key:
                self.graph.clear()
                self.key = key
            self.template, self.history = op, history
            video, action, finite = self.graph(
                zv=zv,
                za=za,
                history=history.action,
                ref=op.ref,
                context=op.condition["context"],
                mask=op.condition["context_mask"],
                schedule=op.schedule,
                sigmas_v=op.sigmas_v,
                sigmas_a=op.sigmas_a,
            )
            self.engine.validate_predicate(
                finite, "Nonfinite sampler input or model output; state not committed"
            )
            video_calls, action_calls, kv, prefix = self.metadata
            op.video_block_calls, op.block_calls, op.kv = (
                list(video_calls),
                list(action_calls),
                list(kv),
            )
            op.prefix_tokens = prefix
            result = copy.copy(self.result)
            result.video, result.action = video, action
            return result, [result.action]

    def close(self):
        self.graph.clear()
        self.key = None
        self.graph.forward = None
        self.template = self.history = self.result = self.metadata = None
