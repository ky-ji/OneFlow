# Copyright (C) 2026 Xiaomi Corporation.
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static Qwen3-VL prefill, returning only the K/V consumed by the action head.

Adapted from the pinned Apache-2.0 HF modeling_mibot.py; see
THIRD_PARTY_NOTICES.md for upstream attribution and license terms.
Every image and all consumed decoder computations run on every request.
"""

import sys
from types import MethodType

import torch
import torch.nn.functional as F

from oneflow_policy.infer.common.compilation import compile_bf16
from oneflow_policy.infer.common.projections import _view
from oneflow_policy.infer.common.pure import PureGraphForward


def _vision_attention(attention, lengths, native):
    local = _view(attention)

    def forward(self, hidden_states, cu_seqlens=None, position_embeddings=None, **kwargs):
        length = len(hidden_states)
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(length, 3, self.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        q, k = native.apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        chunks = [torch.split(x.transpose(0, 1).unsqueeze(0), lengths, dim=2) for x in (q, k, v)]
        outputs = [
            native.ALL_ATTENTION_FUNCTIONS["sdpa"](
                self,
                qi,
                ki,
                vi,
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0,
                is_causal=False,
            )[0]
            for qi, ki, vi in zip(*chunks)
        ]
        return self.proj(torch.cat(outputs, dim=1).reshape(length, -1).contiguous())

    local.forward = MethodType(forward, local)
    return local


class XiaomiBackboneEngine:
    """One static prefill graph; actual prompt/mask/grid values invalidate it."""

    def __init__(
        self,
        model,
        *,
        compile=False,
        packed=False,
        linear_patch=False,
        attention=None,
        gemm_backends="ATEN",
    ):
        if model.training or next(model.parameters()).device.type != "cuda":
            raise ValueError("Xiaomi operator execution requires CUDA eval mode")
        self.model, self.compile, self.packed = model, compile, packed
        self.linear_patch = linear_patch or packed
        self.attention = attention
        self.gemm_backends = gemm_backends
        self.key = self.executor = None
        self.position_ids = None
        self.captures = 0

    def prepare(self, inputs):
        from transformers.masking_utils import create_causal_mask

        native = sys.modules[type(self.model).__module__]
        qwen = self.model.vlm.model
        vision, language = qwen.visual, qwen.language_model
        if any(x.config._attn_implementation != "sdpa" for x in (vision, language)):
            raise ValueError("Xiaomi static prefill currently requires SDPA")
        ids, mask, grid = (inputs[k] for k in ("input_ids", "attention_mask", "image_grid_thw"))
        if len(ids) != 1 or "pixel_values_videos" in inputs:
            raise ValueError("Xiaomi static prefill supports one image-observation request")
        lengths = tuple(int(h * w) for t, h, w in grid.cpu().tolist() for _ in range(t))
        indices = torch.nonzero((ids == qwen.config.image_token_id).flatten(), as_tuple=True)[0]
        if len(indices) != sum(lengths) // vision.spatial_merge_unit:
            raise ValueError("Xiaomi image tokens do not match the vision grid")
        pos = vision.fast_pos_embed_interpolate(grid)
        rotary = vision.rot_pos_emb(grid).reshape(sum(lengths), -1)
        rotary = torch.cat((rotary, rotary), dim=-1)
        vision_rope = (rotary.cos(), rotary.sin())
        positions, _ = qwen.get_rope_index(ids, image_grid_thw=grid, attention_mask=mask)
        self.position_ids = positions
        embedded = language.embed_tokens(ids)
        causal = create_causal_mask(
            config=language.config,
            input_embeds=embedded,
            attention_mask=mask,
            cache_position=torch.arange(ids.shape[1], device=ids.device),
            past_key_values=None,
            position_ids=positions[0],
        )
        text_rope = language.rotary_emb(embedded, positions)
        blocks = []
        for block in vision.blocks:
            local = _view(block)
            local.attn = _vision_attention(block.attn, lengths, native)
            blocks.append(local)

        packed = []
        for i, layer in enumerate(language.layers):
            attn, mlp = layer.self_attn, layer.mlp
            projections = (attn.q_proj, attn.k_proj, attn.v_proj)
            if self.packed and any(
                x.bias is not None for x in (*projections, mlp.gate_proj, mlp.up_proj)
            ):
                raise ValueError("Xiaomi packed prefill requires bias-free language projections")
            packed.append(
                (
                    tuple(x.out_features for x in projections),
                    torch.cat([x.weight.detach() for x in projections]) if self.packed else None,
                    torch.cat((mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()))
                    if self.packed and i < len(language.layers) - 1
                    else None,
                    attn.o_proj.weight.detach(),
                    mlp.down_proj.weight.detach(),
                )
            )
        start = len(language.layers) - len(self.model.dit.layers)
        if start < len(vision.deepstack_merger_list):
            raise ValueError("Unsupported Xiaomi decoder/deepstack configuration")

        def forward(pixel_values, input_ids):
            if self.linear_patch:
                patch = vision.patch_embed.proj
                hidden = F.linear(
                    pixel_values.to(vision.dtype), patch.weight.flatten(1), patch.bias
                )
            else:
                hidden = vision.patch_embed(pixel_values.to(vision.dtype))
            hidden = hidden + pos
            deep = []
            for i, block in enumerate(blocks):
                hidden = block(hidden, cu_seqlens=None, position_embeddings=vision_rope)
                if i in vision.deepstack_visual_indexes:
                    deep.append(
                        vision.deepstack_merger_list[vision.deepstack_visual_indexes.index(i)](
                            hidden
                        )
                    )
            images = vision.merger(hidden)
            hidden = language.embed_tokens(input_ids)
            hidden.flatten(0, 1).index_copy_(0, indices, images.to(hidden.dtype))
            cache = []
            for i, layer in enumerate(language.layers):
                residual = hidden
                normalized = layer.input_layernorm(hidden)
                attn = layer.self_attn
                shape = (*normalized.shape[:-1], -1, attn.head_dim)
                widths, weight, gate_up, out_weight, down_weight = packed[i]
                if weight is None:
                    q, k, v = (
                        attn.q_proj(normalized),
                        attn.k_proj(normalized),
                        attn.v_proj(normalized),
                    )
                else:
                    q, k, v = F.linear(normalized, weight).split(widths, dim=-1)
                q = attn.q_norm(q.view(shape)).transpose(1, 2)
                k = attn.k_norm(k.view(shape)).transpose(1, 2)
                v = v.view(shape).transpose(1, 2)
                q, k = native.apply_rotary_pos_emb(q, k, *text_rope)
                if i >= start:
                    cache.append((k, v))
                # The final layer's output has no consumer: the DiT only reads
                # its normalized/rotated K/V. Never compute unused logits/norm.
                if i == len(language.layers) - 1:
                    break
                output, _ = native.ALL_ATTENTION_FUNCTIONS["sdpa"](
                    attn,
                    q,
                    k,
                    v,
                    causal,
                    dropout=0.0,
                    scaling=attn.scaling,
                )
                hidden = residual + F.linear(
                    output.reshape(*normalized.shape[:-1], -1).contiguous(),
                    out_weight,
                    attn.o_proj.bias,
                )
                residual = hidden
                normalized = layer.post_attention_layernorm(hidden)
                if gate_up is None:
                    hidden = residual + layer.mlp(normalized)
                else:
                    gate, up = F.linear(normalized, gate_up).chunk(2, dim=-1)
                    hidden = residual + F.linear(
                        layer.mlp.act_fn(gate) * up, down_weight, layer.mlp.down_proj.bias
                    )
                if i < len(deep):
                    flat = hidden.flatten(0, 1)
                    values = flat.index_select(0, indices).clone() + deep[i].to(hidden.dtype)
                    flat.index_copy_(0, indices, values)
            return tuple(cache)

        if self.compile:
            forward = compile_bf16(
                forward,
                gemm_backends=self.gemm_backends,
                attention=self.attention,
            )
        self.executor = PureGraphForward(forward, direct_replay=True)
        self.captures += 1

    def __call__(self, inputs, *, metadata=None):
        if metadata is None:
            metadata = tuple(
                (tuple(inputs[name].shape), inputs[name].detach().cpu().numpy().tobytes())
                for name in ("input_ids", "attention_mask", "image_grid_thw")
            )
        pixels = inputs["pixel_values"]
        key = (metadata, pixels.device, pixels.dtype, tuple(pixels.shape))
        if key != self.key:
            self.key = None
            with torch.random.fork_rng(devices=[pixels.device]):
                self.prepare(inputs)
            self.key = key
        return self.executor(pixel_values=pixels, input_ids=inputs["input_ids"])
