"""Opt-in N1.7 operator execution; the shared sampler owns history and RNG.

Rebuild after changing weights, device, dtype, or training state. This engine is
for serial inference on one GPU and never caches observation-dependent features
between requests. Upstream modules and checkpoint parameters are not modified.
"""

from types import MethodType
from oneflow_policy.infer.gr00t.n17_options import current_options

import torch

from oneflow_policy.backends.gr00t_n17 import N17Sampler
from oneflow_policy.infer.gr00t.n17_execution import N17GraphForward as GraphForward
from oneflow_policy.infer.common.projections import _view


def compile_bf16(forward):
    """Compile BF16 operators while retaining native cast boundaries."""
    from oneflow_policy.infer.common.compilation import compile_bf16 as compile_static

    attention = None
    if current_options().sdpa_backend == "cudnn":
        from oneflow_policy.infer.gr00t.n17_attention import (
            cudnn_attention,
            small_or_cudnn_attention,
        )

        attention = (
            small_or_cudnn_attention if current_options().small_attention else cudnn_attention
        )
    return compile_static(
        forward, gemm_backends=current_options().gemm_backends, attention=attention
    )


class StageSharedProjection(torch.nn.Module):
    """Identical condition rows repeat in stage-major order, including batch > 1."""

    def __init__(self, projection, stages):
        super().__init__()
        self.projection, self.stages = projection, stages

    def forward(self, value):
        batch = value.shape[0] // self.stages
        projected = self.projection(value[:batch])
        return projected.repeat(self.stages, 1, 1)


class ConstantProjection(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.register_buffer("value", value.detach())

    def forward(self, *args):
        return self.value


class PreparedAdaLN(torch.nn.Module):
    def __init__(self, native, temb, *, fused=False):
        super().__init__()
        self.norm = native.norm
        scale, shift = native.linear(native.silu(temb)).chunk(2, dim=1)
        self.register_buffer("scale", scale.detach())
        self.register_buffer("shift", shift.detach())
        self.fused = (
            fused and not native.norm.elementwise_affine and not current_options().inductor_adaln
        )

    def forward(self, x, temb=None):
        if self.fused:
            from oneflow_policy.infer.gr00t.n17_kernels import adaln

            return adaln(x, self.scale, self.shift, self.norm.eps)
        return self.norm(x) * (1 + self.scale[:, None]) + self.shift[:, None]


class SelectedCategoryLinear(torch.nn.Module):
    def __init__(self, native, category):
        super().__init__()
        self.register_buffer("weight", native.W[category].detach())
        self.register_buffer("bias", native.b[category].detach())

    def forward(self, value, cat_ids):
        # Keep the native BF16 matmul -> BF16 bias-add rounding boundary.
        return torch.matmul(value, self.weight) + self.bias


def prepared_view(head, stages, times, categories, *, fused=False, exact=False):
    """Static timestep and embodiment precomputation without changing BF16.

    The executor keys these constants by the actual timestep and embodiment
    values. Visual condition projections still run on every invocation.
    """
    if exact:
        local, model = _view(head), _view(head.model)
        local.model = model
    else:
        local = condition_view(head, stages)
        model = local.model
    temb = head.model.timestep_encoder(times)
    model.timestep_encoder = ConstantProjection(temb)
    blocks = []
    for index, block in enumerate(model.transformer_blocks):
        view = _view(block)
        view.norm1 = PreparedAdaLN(block.norm1, temb, fused=fused)
        if fused:
            from diffusers.models.attention_processor import FusedAttnProcessor2_0

            attention = _view(head.model.transformer_blocks[index].attn1)
            attention.fuse_projections()
            attention.set_processor(FusedAttnProcessor2_0())
            if index % 2 == 0 and stages > 1:
                attention.to_kv = StageSharedProjection(attention.to_kv, stages)
            view.attn1 = attention
        blocks.append(view)
    model.transformer_blocks = torch.nn.ModuleList(blocks)
    model.proj_out_1 = ConstantProjection(head.model.proj_out_1(torch.nn.functional.silu(temb)))
    encoder = _view(head.action_encoder)
    positional = encoder.pos_encoding(times[:, None].expand(-1, head.action_horizon))
    encoder.pos_encoding = ConstantProjection(positional)
    decoder = _view(head.action_decoder)
    if not exact and len(set(categories)) == 1:
        category = categories[0]
        for name in ("W1", "W2", "W3"):
            setattr(encoder, name, SelectedCategoryLinear(getattr(encoder, name), category))
        for name in ("layer1", "layer2"):
            setattr(decoder, name, SelectedCategoryLinear(getattr(decoder, name), category))
    local.action_encoder, local.action_decoder = encoder, decoder
    return local


def compact_condition_view(head, image_mask, attention_mask):
    """Remove masked tokens before K/V projection to avoid redundant compute.

    Equal layouts across robots are required; other layouts keep native masks.
    The actual mask values are included in the engine's bounded graph key.
    """
    if not torch.equal(image_mask, image_mask[:1].expand_as(image_mask)) or not torch.equal(
        attention_mask, attention_mask[:1].expand_as(attention_mask)
    ):
        return head
    text = torch.nonzero((~image_mask[0]) & attention_mask[0], as_tuple=True)[0]
    image = torch.nonzero(image_mask[0] & attention_mask[0], as_tuple=True)[0]
    if not len(text) or not len(image):
        return head
    for index, block in enumerate(head.model.transformer_blocks):
        if index % 2:
            continue
        selected = text if index % (2 * head.model.attend_text_every_n_blocks) == 0 else image
        native_forward = block.forward

        def make_forward(original, indices):
            def forward(
                self,
                hidden_states,
                attention_mask=None,
                encoder_hidden_states=None,
                encoder_attention_mask=None,
                temb=None,
            ):
                return original(
                    hidden_states,
                    attention_mask=attention_mask,
                    encoder_hidden_states=encoder_hidden_states.index_select(1, indices),
                    encoder_attention_mask=None,
                    temb=temb,
                )

            return forward

        block.forward = MethodType(make_forward(native_forward, selected), block)
    return head


def condition_view(head, stages):
    local, model = _view(head), _view(head.model)
    blocks = []
    for index, block in enumerate(model.transformer_blocks):
        if index % 2 == 1 and model.config.interleave_self_attention:
            blocks.append(block)
        else:
            view, attention = _view(block), _view(block.attn1)
            attention.to_k = StageSharedProjection(attention.to_k, stages)
            attention.to_v = StageSharedProjection(attention.to_v, stages)
            view.attn1 = attention
            blocks.append(view)
    model.transformer_blocks = torch.nn.ModuleList(blocks)
    local.model = model
    return local


class N17VelocityEngine:
    """Native, shared-KV, or compiler-fused velocity under CUDA Graph replay."""

    def __init__(
        self,
        head,
        *,
        mode="prepared_exact_graph",
        warm_graph=False,
        packed_cross_kv=False,
    ):
        if mode not in (
            "graph",
            "prepared_exact_graph",
            "shared_graph",
            "compiled_graph",
            "tuned_graph",
            "tuned_compiled_graph",
            "fused_graph",
            "compact_graph",
            "compact_compiled_graph",
        ):
            raise ValueError(f"Unsupported N1.7 operator mode: {mode}")
        if head.training or next(head.parameters()).device.type != "cuda":
            raise ValueError("N1.7 operator engine requires an eval model on CUDA")
        self.head, self.mode = head, mode
        if packed_cross_kv and mode != "compact_compiled_graph":
            raise ValueError("Packed cross K/V requires compact_compiled_graph")
        self.packed_cross_kv = packed_cross_kv
        self.executors = {}
        self.warm_graph = warm_graph
        self.warm_executors = {}
        self.time_grids = {}

    def _executor(self, head, times, context, stages, *, time_key=None):
        if head is not self.head or head.training:
            raise ValueError("Rebuild the N1.7 engine after replacing/training its head")
        key = stages
        prepared = self.mode.startswith("tuned") or self.mode in (
            "fused_graph",
            "compact_graph",
            "compact_compiled_graph",
            "prepared_exact_graph",
        )
        if prepared:
            if self.mode == "prepared_exact_graph":
                values = list(time_key) if time_key is not None else times.detach().cpu().tolist()
            else:
                values = torch.cat((times, context[2])).detach().cpu().tolist()
            key = (stages, tuple(values))
            if self.mode.startswith("compact"):
                key += tuple(
                    (tuple(mask.shape), mask.detach().cpu().numpy().tobytes())
                    for mask in context[3:]
                )
        if key not in self.executors:
            if len(self.executors) >= 8:
                self.executors.pop(next(iter(self.executors)))
            with torch.random.fork_rng(devices=[times.device]):
                if prepared:
                    local = prepared_view(
                        head,
                        stages,
                        times,
                        values[len(times) :],
                        fused=self.mode == "fused_graph" or self.mode.startswith("compact"),
                        exact=self.mode == "prepared_exact_graph",
                    )
                    if self.mode.startswith("compact"):
                        local = compact_condition_view(local, context[3], context[4])
                else:
                    local = (
                        condition_view(head, stages)
                        if stages > 1 and self.mode != "graph"
                        else head
                    )

                bank = None
                if self.packed_cross_kv:
                    from oneflow_policy.infer.gr00t.n17_cross_kv import install_packed_cross_kv

                    bank = install_packed_cross_kv(
                        local,
                        head,
                        context[3],
                        context[4],
                        stages,
                    )

                def forward(actions, times, context):
                    if bank is not None:
                        bank.prepare(context[0])
                    return N17Sampler.velocity(local, actions, times, context)

                if "compiled" in self.mode:
                    forward = compile_bf16(forward)
                self.executors[key] = GraphForward(forward)
        return key, self.executors[key]

    def velocity(self, head, actions, times, context, *, stages=1):
        if stages < 1 or len(actions) % stages:
            raise ValueError("Invalid stage-major N1.7 batch")
        _, executor = self._executor(head, times, context, stages)
        return executor(actions=actions, times=times, context=context)

    def warm_trajectory(self, sampler, head, history, noise, context):
        cfg = sampler.config
        time_key = tuple(
            int(i / cfg.steps * head.num_timestep_buckets)
            for i in range(cfg.steps)
            for _ in range(len(noise))
        )
        schedule_key = (time_key, noise.device)
        if schedule_key not in self.time_grids:
            if len(self.time_grids) >= 8:
                self.time_grids.pop(next(iter(self.time_grids)))
            self.time_grids[schedule_key] = torch.tensor(time_key, device=noise.device)
        times = self.time_grids[schedule_key]
        repeated = (
            sampler.repeat(context, cfg.steps)
            if self.mode not in ("graph", "prepared_exact_graph")
            else context
        )
        key, velocity = self._executor(head, times, repeated, cfg.steps, time_key=time_key)
        key = (key, cfg, id(sampler))
        if key not in self.warm_executors:
            if len(self.warm_executors) >= 8:
                self.warm_executors.pop(next(iter(self.warm_executors)))

            def forward(history, noise, context):
                return sampler.warm_update(
                    head,
                    history,
                    noise,
                    context,
                    velocity_fn=velocity.forward,
                    check_finite=False,
                    times=times,
                )

            self.warm_executors[key] = GraphForward(forward)
        result, finite = self.warm_executors[key](history=history, noise=noise, context=context)
        if not bool(finite):
            raise ValueError("Nonfinite sampler input or model output; state not committed")
        return result


def install_feature_encoder(head, *, compile=False):
    """Graph the four VL feature layers and the state encoder at their boundary."""
    from transformers.feature_extraction_utils import BatchFeature

    original = head._encode_features
    encode_features = original

    def encode(backbone_features, state, embodiment_id):
        output = encode_features(
            BatchFeature(data=dict(backbone_features=backbone_features)),
            BatchFeature(data=dict(state=state, embodiment_id=embodiment_id)),
        )
        return output.backbone_features, output.state_features

    if compile:
        encode = compile_bf16(encode)
    engine = GraphForward(encode)

    def forward(self, backbone_output, action_input):
        features, state = engine(
            backbone_features=backbone_output.backbone_features,
            state=action_input.state,
            embodiment_id=action_input.embodiment_id,
        )
        # Match the upstream helper's BatchFeature mutation.
        backbone_output["backbone_features"] = features
        return BatchFeature(data=dict(backbone_features=features, state_features=state))

    head._encode_features = MethodType(forward, head)
    return original, engine
