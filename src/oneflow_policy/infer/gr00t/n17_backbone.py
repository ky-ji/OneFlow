# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Static-metadata Qwen3-VL execution for the pinned N1.7 inference runtime.

Uses native parameters, layers, position builders and SDPA. Adapted from the
Apache-2.0 Transformers Qwen3-VL implementation (Copyright 2025 Qwen team and
HuggingFace Inc.). Pixels are refreshed on every request. Every vision and
language layer executes on every request. Rebuild after weight edits.
"""

from types import MethodType

import torch
import torch.nn.functional as F

from oneflow_policy.infer.gr00t.n17_execution import N17GraphForward as GraphForward
from oneflow_policy.infer.common.projections import _view


def _vision_attention(attention, lengths):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

    def forward(
        self,
        hidden_states,
        cu_seqlens=None,
        rotary_pos_emb=None,
        position_embeddings=None,
        **kwargs,
    ):
        length = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(length, 3, self.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        q, k, v = (value.transpose(0, 1).unsqueeze(0) for value in (q, k, v))
        chunks = (torch.split(value, lengths, dim=2) for value in (q, k, v))
        outputs = [
            F.scaled_dot_product_attention(qi, ki, vi, dropout_p=0.0, scale=self.scaling).transpose(
                1, 2
            )
            for qi, ki, vi in zip(*chunks)
        ]
        return self.proj(torch.cat(outputs, dim=1).reshape(length, -1).contiguous())

    local = _view(attention)
    local.forward = MethodType(forward, local)
    return local


def _packed_language_layer(layer):
    """Pack Q/K/V and gate/up GEMMs without changing the stored BF16 weights."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        ALL_ATTENTION_FUNCTIONS,
        apply_rotary_pos_emb,
    )

    local, attention, mlp = _view(layer), _view(layer.self_attn), _view(layer.mlp)
    # Transformers' hidden-state recorder restores forward as an instance-bound
    # method. A shallow copy otherwise still executes the source layer and its
    # unmodified children, silently bypassing the packed projections.
    if getattr(layer.forward, "__self__", None) is not layer:
        raise ValueError("Unsupported custom decoder forward; rebuild the native N1.7 backbone")
    local.forward = MethodType(layer.forward.__func__, local)
    projections = (attention.q_proj, attention.k_proj, attention.v_proj)
    widths = tuple(p.out_features for p in projections)
    weight = torch.cat([p.weight.detach() for p in projections])
    bias = (
        None if projections[0].bias is None else torch.cat([p.bias.detach() for p in projections])
    )
    gate_up = torch.cat((mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()))

    def attend(self, hidden_states, position_embeddings, attention_mask, **kwargs):
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        projected = F.linear(hidden_states, weight, bias)
        q, k, v = projected.split(widths, dim=-1)
        q = self.q_norm(q.reshape(shape)).transpose(1, 2)
        k = self.k_norm(k.reshape(shape)).transpose(1, 2)
        v = v.reshape(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        result, weights = ALL_ATTENTION_FUNCTIONS["sdpa"](
            self, q, k, v, attention_mask, dropout=0.0, scaling=self.scaling
        )
        return self.o_proj(result.reshape(*hidden_states.shape[:-1], -1).contiguous()), weights

    def feed_forward(self, value):
        projected = F.linear(value, gate_up)
        gate, up = projected.chunk(2, dim=-1)
        return self.down_proj(self.act_fn(gate) * up)

    attention.forward = MethodType(attend, attention)
    mlp.forward = MethodType(feed_forward, mlp)
    local.self_attn, local.mlp = attention, mlp
    return local


class N17BackboneEngine:
    """One bounded graph, recaptured if any prompt, mask or image grid changes."""

    def __init__(
        self,
        backbone,
        *,
        compile=False,
        packed=False,
    ):
        import transformers

        if transformers.__version__ != "4.57.3":
            raise ValueError("N1.7 backbone execution is verified for Transformers 4.57.3")
        if backbone.training or next(backbone.parameters()).device.type != "cuda":
            raise ValueError("N1.7 backbone execution requires CUDA eval mode")
        self.backbone, self.compile = backbone, compile
        self.packed = packed
        self.key = self.executor = None
        self.captures = 0

    def _prepare(self, inputs):
        from transformers.masking_utils import create_causal_mask

        qwen = self.backbone.model.model
        vision, language = qwen.visual, qwen.language_model
        if (
            vision.config._attn_implementation != "sdpa"
            or language.config._attn_implementation != "sdpa"
        ):
            raise ValueError("Static N1.7 backbone currently supports the pinned SDPA runtime")
        ids, mask, grid = (inputs[key] for key in ("input_ids", "attention_mask", "image_grid_thw"))
        if bool((ids == qwen.config.video_token_id).any()):
            raise ValueError("Static N1.7 backbone accepts image observations, not video tokens")
        if len(language.layers) <= len(vision.deepstack_merger_list):
            raise ValueError("Unsupported hidden-state tap inside a deepstack layer")
        lengths = tuple(int(h * w) for t, h, w in grid.cpu().tolist() for _ in range(t))
        visual_indices = torch.nonzero(
            (ids == qwen.config.image_token_id).flatten(), as_tuple=True
        )[0]
        if visual_indices.numel() != sum(lengths) // vision.spatial_merge_unit:
            raise ValueError("Image token count does not match the vision grid")
        pos = vision.fast_pos_embed_interpolate(grid)
        rotary = vision.rot_pos_emb(grid).reshape(sum(lengths), -1)
        rotary = torch.cat((rotary, rotary), dim=-1)
        vision_rope = (rotary.cos(), rotary.sin())
        positions, _ = qwen.get_rope_index(ids, image_grid_thw=grid, attention_mask=mask)
        cache_position = torch.arange(ids.shape[1], device=ids.device)
        embedded = language.embed_tokens(ids)
        causal_mask = create_causal_mask(
            config=language.config,
            input_embeds=embedded,
            attention_mask=mask,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=positions[0],
        )
        text_rope = language.rotary_emb(embedded, positions)
        blocks = []
        for block in vision.blocks:
            local = _view(block)
            local.attn = _vision_attention(local.attn, lengths)
            blocks.append(local)
        mergers = list(vision.deepstack_merger_list)
        merger = vision.merger
        layers = (
            [_packed_language_layer(layer) for layer in language.layers]
            if self.packed
            else language.layers
        )

        def forward(pixel_values, input_ids):
            if self.packed:
                patch = vision.patch_embed.proj
                hidden = (
                    F.linear(pixel_values.to(vision.dtype), patch.weight.flatten(1), patch.bias)
                    + pos
                )
            else:
                hidden = vision.patch_embed(pixel_values.to(vision.dtype)) + pos
            deep = []
            for index, block in enumerate(blocks):
                hidden = block(hidden, cu_seqlens=None, position_embeddings=vision_rope)
                if index in vision.deepstack_visual_indexes:
                    deep.append(mergers[vision.deepstack_visual_indexes.index(index)](hidden))
            images = merger(hidden)
            hidden = language.embed_tokens(input_ids)
            flat = hidden.flatten(0, 1)
            flat.index_copy_(0, visual_indices, images.to(hidden.dtype))
            for index, layer in enumerate(layers):
                hidden = layer(
                    hidden,
                    position_embeddings=text_rope,
                    attention_mask=causal_mask,
                    position_ids=positions[0],
                    past_key_values=None,
                    cache_position=cache_position,
                    use_cache=False,
                )
                if index < len(deep):
                    flat = hidden.flatten(0, 1)
                    values = flat.index_select(0, visual_indices).clone() + deep[index].to(
                        hidden.dtype
                    )
                    flat.index_copy_(0, visual_indices, values)
            # Native outer CausalLM output_hidden_states[-1] is the last decoder
            # output, before final RMSNorm. Its unused norm/logits can be omitted.
            return hidden

        if self.compile:
            from oneflow_policy.infer.gr00t.n17 import compile_bf16

            forward = compile_bf16(forward)
        self.executor = GraphForward(forward)
        self.captures += 1

    def __call__(self, inputs):
        from transformers.feature_extraction_utils import BatchFeature

        metadata = []
        for name in ("input_ids", "attention_mask", "image_grid_thw"):
            value = inputs[name]
            metadata.append((tuple(value.shape), value.detach().cpu().numpy().tobytes()))
        key = tuple(metadata) + (
            inputs["pixel_values"].device,
            inputs["pixel_values"].dtype,
            tuple(inputs["pixel_values"].shape),
        )
        if key != self.key:
            self.key = None
            self._prepare(inputs)
            self.key = key
        features = self.executor(pixel_values=inputs["pixel_values"], input_ids=inputs["input_ids"])
        return BatchFeature(
            data=dict(
                backbone_features=features,
                backbone_attention_mask=inputs["attention_mask"] == 1,
                image_mask=inputs["input_ids"] == self.backbone.model.config.image_token_id,
            )
        )


def install_static_backbone(
    backbone,
    *,
    compile=False,
    packed=False,
):
    engine = N17BackboneEngine(
        backbone,
        compile=compile,
        packed=packed,
    )
    original = backbone.forward

    def forward(self, inputs):
        return engine(inputs)

    backbone.forward = MethodType(forward, backbone)
    return original, engine
