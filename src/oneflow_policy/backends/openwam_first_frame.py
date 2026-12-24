# SPDX-License-Identifier: Apache-2.0
# Copyright (c) OpenWAM Authors.
# Modified by OneFlow Authors for isolated first-frame OneFlow execution.
"""Exact current-observation KV prefill for OpenWAM's isolated first-frame mask.

This is observation conditioning, recomputed on every request. It is not a
cross-request DiT cache. No future video tokens enter the model in this path.
The video return is only a placeholder for the native sampler interface and
must never be decoded as a generated video.
"""

import copy

import torch
from oneflow_policy.backends.openwam_stages import JointStages, repeat_inputs


class _BroadcastCondition(torch.nn.Module):
    """An observation-local projection result, broadcast over denoising rows."""

    def __init__(self, value, input_shape):
        super().__init__()
        self.register_buffer("value", value.detach(), persistent=False)
        self.input_shape = tuple(input_shape)

    def forward(self, inputs):
        if inputs.ndim != 3 or tuple(inputs.shape[1:]) != self.input_shape:
            raise ValueError("Cached conditioning projection received a different token shape")
        return self.value.expand(inputs.shape[0], -1, -1)


def _module_view(module):
    """Share native parameters while keeping module substitutions local."""
    result = copy.copy(module)
    result._modules = module._modules.copy()
    return result


class FirstFrameStages(JointStages):
    def __init__(
        self,
        architecture,
        inputs,
        schedule,
        inactive=None,
        *,
        cache_action_context=True,
        engine=None,
    ):
        super().__init__(architecture, inputs, schedule, inactive)
        if getattr(architecture, "_compiled_mot_run_joint_loop", None) is not None or getattr(
            self.vb, "_wan_blocks_compile_enabled", False
        ):
            raise ValueError("Isolated first-frame inference requires compile disabled")
        if (
            self.driver.attention_mask_mode != "isolated"
            or self.vb.video_attention_mask_mode != "first_frame_causal"
        ):
            raise ValueError("First-frame inference requires isolated / first_frame_causal masks")
        if self.ref is None or self.ref.shape != inputs["latents"][:, :, :1].shape:
            raise ValueError("First-frame inference requires exactly one clean current frame")
        validate = None if engine is None else getattr(engine, "validate_first_frame", None)
        if validate is not None:
            validate(inputs["latents"][:, :, :1], self.ref)
        elif not torch.equal(inputs["latents"][:, :, :1], self.ref):
            raise ValueError("The first-frame latent must equal the native clean boundary")
        if (
            inputs.get("force_per_token_t_mod", True) is not True
            or inputs.get("zero_clean_prefix_t_mod", True) is not True
        ):
            raise ValueError("First-frame time modulation must stay on the native clean boundary")
        for key in (
            "vace_context",
            "control_camera_latents_input",
            "motion_bucket_id",
            "y",
            "clip_feature",
        ):
            if inputs.get(key) is not None:
                raise ValueError(f"First-frame inference does not support {key}")
        self.condition = architecture._append_proprio_context_token(
            {key: value for key, value in inputs.items() if key != "proprio"}, inputs.get("proprio")
        )
        context = self.condition.get("context")
        if (
            context is not None
            and self.condition.get("context_mask") is None
            and self.condition.get("seq_lens") is not None
        ):
            self.condition["context_mask"] = (
                torch.arange(context.shape[1], device=context.device)[None]
                < self.condition["seq_lens"][:, None]
            )
        self.video_block_calls = []
        self.kv = []
        self.action_context_projection_calls = 0
        self.action_backend = self.ab
        self.engine = engine
        self.retain_prefill = len(self.schedule) > 2
        if engine is not None:
            self.action_context_projection_calls = engine.prepare_context(inputs)
            return
        # N1 has one row and one traversal: no projection can be reused.
        if cache_action_context and len(self.schedule) > 2:
            self.prefill_action_context()
        self.prefill()

    def prefill_action_context(self):
        """Reuse native text embedding and attention forward with fixed K/V.

        Each stage owns its module views and conditioning tensors. The loaded
        architecture is never patched, and no cache survives this observation.
        Native prepare_state, cross-attention, masks, gates and FFNs still run.
        """
        context = self.condition.get("context")
        # Lightweight adapter fixtures need no conditioning projection cache.
        if context is None or not isinstance(self.ab, torch.nn.Module):
            return
        if (
            context.shape[0] != 1
            or not hasattr(self.ab, "text_embedding")
            or not hasattr(self.ab, "blocks")
            or len(self.ab.blocks) != self.depth
        ):
            raise ValueError(
                "Conditioning K/V prefill requires the native single-episode ActionDiT"
            )
        projected = self.ab.text_embedding(context.to(dtype=self.arch.dtype))
        backend = _module_view(self.ab)
        backend.text_embedding = _BroadcastCondition(projected, context.shape[1:])
        blocks = []
        for block in self.ab.blocks:
            attention = block.cross_attn
            key = attention.norm_k(attention.k(projected))
            value = attention.v(projected)
            self.action_context_projection_calls += 2
            cached_attention = _module_view(attention)
            cached_attention.k = _BroadcastCondition(key, projected.shape[1:])
            cached_attention.norm_k = torch.nn.Identity()
            cached_attention.v = _BroadcastCondition(value, projected.shape[1:])
            cached_block = _module_view(block)
            cached_block.cross_attn = cached_attention
            blocks.append(cached_block)
        backend.blocks = torch.nn.ModuleList(blocks)
        self.action_backend = backend

    def prefill(self):
        if self.kv:
            raise RuntimeError("A current observation can only be prefilled once")
        kw = dict(self.condition)
        kw.update(
            latents=self.ref,
            timestep=self.schedule[:1, 0].to(self.arch.dtype),
            force_per_token_t_mod=True,
            zero_clean_prefix_t_mod=True,
            num_clean_prefix_frames=1,
        )
        vs = self.vb.prepare(**kw)
        if vs.grid_frames != 1:
            raise ValueError("Unexpected first-frame patch grid")
        for depth in range(self.depth):
            q, k, v, post = self.vb.pre_attn_at_layer(depth, vs)
            self.kv.append((k.detach(), v.detach()))
            self.video_block_calls.append((depth, len(k)))
            # The final video suffix/head cannot influence any action KV.
            if depth + 1 < self.depth:
                out = self.driver._mixed_attention(q, k, v, attn_mask=None)
                vs = self.vb.post_attn_at_layer(depth, vs, out, post)

    def full(self, videos, actions, indices=None):
        if self.engine is not None:
            return self.engine.full(self, videos, actions, indices)
        count = len(actions)
        indices = torch.arange(count, device=actions.device) if indices is None else indices
        condition = repeat_inputs(self.condition, count)
        ast = self.action_backend.prepare_state(
            actions.to(self.arch.dtype),
            self.schedule[indices, 1].to(self.arch.dtype),
            context=condition.get("context"),
            context_mask=condition.get("context_mask"),
        )
        for depth, (vk, vv) in enumerate(self.kv):
            q, k, v, post = self.ab.pre_attn_at_layer(depth, ast)
            out = self.driver._mixed_attention(
                q,
                torch.cat((vk.expand(count, -1, -1), k), dim=1),
                torch.cat((vv.expand(count, -1, -1), v), dim=1),
                attn_mask=None,
            )
            ast = self.action_backend.post_attn_at_layer(depth, ast, out, post)
            self.block_calls.append((depth, count))
        return torch.zeros_like(videos), self.ab.extract_prediction(ast), {}
