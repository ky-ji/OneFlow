# Copyright (C) 2026 Xiaomi Corporation.
# SPDX-License-Identifier: Apache-2.0
"""Prepared OneFlow action operators; weights and upstream modules stay intact.

Adapted from the pinned modeling_mibot.py, licensed under Apache-2.0.
See THIRD_PARTY_NOTICES.md for upstream attribution and license terms.
"""

from types import SimpleNamespace

import torch

from oneflow_policy.backends.xiaomi_model import ModelAdapter
from oneflow_policy.infer.common.compilation import compile_bf16
from oneflow_policy.infer.common.pure import PureGraphForward
from oneflow_policy.infer.xiaomi.backbone import XiaomiBackboneEngine


class PreparedLayer(torch.nn.Module):
    def __init__(self, native, time_embedding):
        super().__init__()
        self.native = native
        self.register_buffer("modulation", (native.adaln_table[None] + time_embedding).detach())

    def forward(self, hidden, cache, rope, mask):
        n = self.native
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.modulation.chunk(6, dim=1)
        residual = hidden
        hidden = n.input_layernorm(hidden)
        hidden = hidden * (1 + scale_a) + shift_a
        hidden = n.attn(hidden, cache, rope, mask)
        hidden = n.middle_layernorm(residual + gate_a * hidden)
        residual = hidden
        hidden = n.post_layernorm(hidden)
        hidden = hidden * (1 + scale_m) + shift_m
        hidden = n.mlp(hidden)
        return n.final_layernorm(residual + gate_m * hidden)


class XiaomiVelocityEngine:
    def __init__(
        self,
        model,
        *,
        compile=False,
        attention=None,
        gemm_backends="ATEN",
    ):
        self.model, self.compile, self.attention = model, compile, attention
        self.gemm_backends = gemm_backends
        self.key = self.executor = None

    def prepare(self, times):
        model = self.model
        time_embedding = model.t_projector(model.t_embedder(times[:, 0, 0] * 1000))
        time_embedding = time_embedding.view(len(times), 6, -1)
        layers = [PreparedLayer(layer, time_embedding) for layer in model.dit.layers]

        def forward(actions, context):
            noisy = model.action_projector(actions * context["action_mask"])
            state = context["state_embed"]
            sink = model.sink.weight[None].repeat(len(state), 1, 1)
            hidden = torch.cat((sink, state, noisy), dim=1).contiguous()
            caches = context["past_key_values"][-len(layers) :]
            for layer, cache in zip(layers, caches):
                hidden = layer(hidden, cache, context["position_embeds"], context["attn_mask"])
            return model.action_output_layer(hidden[:, -noisy.shape[1] :, :])

        if self.compile:
            forward = compile_bf16(
                forward,
                gemm_backends=self.gemm_backends,
                attention=self.attention,
            )
        self.executor = PureGraphForward(forward, direct_replay=True)

    def __call__(self, context, actions, times):
        key = (
            tuple(times.shape),
            times.dtype,
            times.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes(),
            actions.device,
            actions.dtype,
        )
        if key != self.key:
            self.key = None
            with torch.random.fork_rng(devices=[actions.device]):
                self.prepare(times)
            self.key = key
        return self.executor(actions=actions, context=context.expanded(len(actions)))


class OperatorAdapter(ModelAdapter):
    """Opt-in OneFlow-only adapter; no Native or baseline-method installation."""

    def __init__(
        self,
        model,
        config,
        *,
        sampler=None,
        compile=False,
        packed=False,
        linear_patch=False,
        attention=None,
        gemm_backends="ATEN",
    ):
        if config.method != "oneflow":
            raise ValueError("Xiaomi operator execution is only enabled for OneFlow")
        super().__init__(model, config, sampler=sampler)
        self.backbone = XiaomiBackboneEngine(
            model,
            compile=compile,
            packed=packed,
            linear_patch=linear_patch,
            attention=attention,
            gemm_backends=gemm_backends,
        )
        self.velocity_engine = XiaomiVelocityEngine(
            model,
            compile=compile,
            attention=attention,
            gemm_backends=gemm_backends,
        )

    def prefill(self, **kwargs):
        metadata = kwargs.pop("_oneflow_metadata", None)
        cache = self.backbone(kwargs, metadata=metadata)
        return SimpleNamespace(
            past_key_values=cache,
            position_ids=self.backbone.position_ids,
            attention_mask=kwargs["attention_mask"],
        )

    def velocity(self, context, actions, time):
        # Keep the five cold calls on the native BF16 path. Warm OneFlow uses
        # one N-stage call, with current-frame context refreshed on every call.
        if len(actions) == self.config.steps:
            return self.velocity_engine(context, actions, time)
        return super().velocity(context, actions, time)
