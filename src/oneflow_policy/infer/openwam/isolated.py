"""Isolated OpenWAM current-frame/action CUDA execution; no residual reuse."""

import threading
from contextlib import nullcontext

import torch
from torch.nn import functional as F

from oneflow_policy.infer.common.execution import GraphForward
from oneflow_policy.infer.common.wan import (
    ImageVAE,
    PackedQKV,
    fuse_image_norms,
    reset_packed,
    view,
)
from oneflow_policy.infer.common.wan_execution import (
    CleanTimeProjection,
    NativeGuard,
    prefix_view,
    install_state_plan,
    TunedFFN,
    TunedLinear,
    tuned_linear,
)


class IsolatedEngine:
    def __init__(self, architecture, *, fused=True, tune=False):
        driver = architecture.mot_driver or architecture.build_mot_driver()
        if (
            driver.attention_mask_mode != "isolated"
            or architecture.video_backbone.video_attention_mask_mode != "first_frame_causal"
        ):
            raise ValueError("Isolated engine requires isolated/first_frame_causal masks")
        if next(architecture.parameters()).device != torch.device("cuda:0"):
            raise ValueError("Isolated engine requires one visible CUDA device")
        if not architecture._use_proprioception_context or architecture.proprio_dim != 20:
            raise ValueError("Isolated OpenWAM engine requires current 20D proprioception")
        self.architecture = architecture
        self.dtype = architecture.dtype
        self.fused = fused
        self.paired_rope = tune and self.dtype == torch.bfloat16
        self.reuse_rope_partner = False
        self.following_norm = self.asynchronous_requests = False
        self.time_precomputation = None
        self.features = {}
        from oneflow_policy.infer.fastwam.profile import hardware_profile

        self.hardware_profile = hardware_profile(next(architecture.parameters()).device)
        self.prefix_key_tile = self.hardware_profile.prefix_key_tile if self.paired_rope else 64
        self.lock = threading.RLock()
        self.closed = False
        self.native_vae = architecture.video_backbone.vae
        self.native_components = (
            architecture.video_backbone.dit,
            architecture.action_backbone,
            architecture.proprio_encoder,
            architecture.video_backbone.text_encoder,
        )
        self.native_frequencies = (
            architecture.video_backbone.dit.freqs,
            architecture.action_backbone.freqs,
        )
        self.frequency_metadata = [
            (f, f._version, f.data_ptr(), f.shape, f.dtype, f.device)
            for group in self.native_frequencies
            for f in (group if isinstance(group, tuple) else (group,))
        ]
        self.guard = NativeGuard(
            (
                architecture.video_backbone.dit,
                architecture.action_backbone,
                architecture.proprio_encoder,
                self.native_vae,
                architecture.video_backbone.text_encoder,
            ),
            fast=tune,
        )
        self.video = view(architecture.video_backbone)
        self.video.dit = prefix_view(
            architecture.video_backbone.dit, pack=self.dtype == torch.bfloat16, preserve_shape=True
        )
        self.action = prefix_view(
            architecture.action_backbone, pack=self.dtype == torch.bfloat16, preserve_shape=True
        )
        self.video.dit.freqs = tuple(f.to("cuda:0") for f in self.video.dit.freqs)
        self.action.freqs = self.action.freqs.to("cuda:0")
        self.video.dit.time_embedding = CleanTimeProjection(self.video.dit.time_embedding)
        self.video.dit.time_projection = CleanTimeProjection(self.video.dit.time_projection)
        if tune and self.dtype == torch.bfloat16:
            # Isolated OpenWAM M120 video and M32/M128 action shapes share
            # the native BF16 Wan GEMM plans; FP32 split-K needs separate plans.
            for block in self.video.dit.blocks[:-1]:
                block.ffn = TunedFFN(block.ffn)
                block.self_attn.o = TunedLinear(block.self_attn.o)
                block.cross_attn.native.q = TunedLinear(block.cross_attn.native.q)
                block.cross_attn.native.o = TunedLinear(block.cross_attn.native.o)
            for block in self.action.blocks:
                block.ffn = TunedFFN(block.ffn)
                block.self_attn.o = TunedLinear(block.self_attn.o)
                block.cross_attn.native.q = TunedLinear(block.cross_attn.native.q)
                block.cross_attn.native.o = TunedLinear(block.cross_attn.native.o)
            for module in self.action.modules():
                if isinstance(module, PackedQKV):
                    module.linear = tuned_linear
        elif tune:
            from oneflow_policy.infer.common.gemm import install, WeightStorageBudget

            storage = WeightStorageBudget()
            install(self.video.dit, storage=storage)
            install(self.action, storage=storage)
        install_state_plan(self.video.dit)
        install_state_plan(self.action)
        if self.paired_rope:
            for expert in (self.video.dit, self.action):
                for block in expert.blocks:
                    block.cross_attn.use_prefix_kernel = True
        self.image_vae = ImageVAE(
            self.native_vae,
            fp32_convolution=tune and self.dtype == torch.float32,
            guard_is_valid=self._validate_image_weights if tune else None,
        )
        if tune and self.dtype == torch.bfloat16:
            fuse_image_norms(self.image_vae.vae.model)
        self.joint_graph = GraphForward(self._joint)
        self.action_graph = GraphForward(self._action)
        self.video_stream, self.action_stream = torch.cuda.Stream(), torch.cuda.Stream()
        self.ready = [torch.cuda.Event() for _ in self.video.dit.blocks]
        self.context_key = None
        self.video_modulation = {}
        self.operator_design = dict(
            fusion="fresh first-frame/action layer pipeline; exact text K/V and packed current-state projection; FP32/BF16 norm/RoPE; residual reuse disabled"
        )

    def _validate_image_weights(self):
        # Validate on every encode, including calls outside model generation.
        # The compiled guard covers the VAE and is also used at model entry;
        # avoid rebuilding the same VAE tensor metadata in Python here.
        self.guard.check()
        return True

    def validate_predicate(self, flag, message):
        checks = getattr(self, "request_checks", None)
        if self.features.get("validation_overlap", False) and checks is not None:
            checks.predicate(flag, message)
        elif not bool(flag):
            raise ValueError(message)

    def validate_first_frame(self, prefix, reference):
        message = "The first-frame latent must equal the native clean boundary"
        if (
            self.features.get("validation_overlap", False)
            and prefix.shape == reference.shape
            and prefix.dtype == reference.dtype
            and prefix.device == reference.device
        ):
            self.validate_predicate((prefix == reference).all(), message)
        elif not torch.equal(prefix, reference):
            raise ValueError(message)

    def prepare_context(self, inputs):
        with self.lock:
            if self.closed:
                raise RuntimeError("Isolated engine is closed")
            self.guard.check()
            current = (
                self.architecture.video_backbone.dit,
                self.architecture.action_backbone,
                self.architecture.proprio_encoder,
                self.architecture.video_backbone.text_encoder,
            )
            if (
                any(a is not b for a, b in zip(current, self.native_components))
                or self.architecture.dtype != self.dtype
                or self.architecture.video_backbone.dit.freqs is not self.native_frequencies[0]
                or self.architecture.action_backbone.freqs is not self.native_frequencies[1]
                or any(
                    f._version != version
                    or f.data_ptr() != pointer
                    or f.shape != shape
                    or f.dtype != dtype
                    or f.device != device
                    for f, version, pointer, shape, dtype, device in self.frequency_metadata
                )
            ):
                raise RuntimeError("Native components changed; rebuild isolated engine")
            context = inputs["context"]
            mask = inputs.get("context_mask")
            if mask is None and inputs.get("seq_lens") is not None:
                mask = (
                    torch.arange(context.shape[1], device=context.device)[None]
                    < inputs["seq_lens"][:, None]
                )
            if mask is None:
                mask = torch.ones(context.shape[:2], device=context.device, dtype=torch.bool)
            key = tuple(
                (id(x), None if x.is_inference() else x._version, x.shape, x.dtype, x.device)
                for x in (context, mask)
            )
            # A generated mask has a new identity; compare its values without
            # retaining a stale state token. Fixed language data can remain warm.
            if (
                self.context_key is not None
                and context.shape == self.context_value.shape
                and context.dtype == self.context_value.dtype
                and context.device == self.context_value.device
            ):
                if torch.equal(context, self.context_value) and torch.equal(
                    mask, self.context_mask
                ):
                    return 0
            if context.shape[0] != 1 or mask.shape != context.shape[:2]:
                raise ValueError("Isolated engine requires one current instruction")
            valid = mask[0].nonzero().flatten()
            for expert in (self.video.dit, self.action):
                expert.text_embedding.prime(context, valid)
                for block in expert.blocks:
                    block.cross_attn.prime(expert.text_embedding.attendable_prefix)
            self.context_key, self.context_mask = key, mask.clone()
            self.context_value = context.detach().clone()
            self.joint_graph.clear()
            self.action_graph.clear()
            return 2 * len(self.action.blocks)

    def _pre(self, expert, block, x, modulation, frequencies, *, video, prepared=None):
        return self._attention_io(
            expert, block, x, modulation, frequencies, video=video, prepared=prepared
        )

    def _modulation_fields(self, block, modulation, *, video):
        if video:
            key = (block, modulation.shape)
            if key not in self.video_modulation:
                self.video_modulation[key] = tuple(
                    v.squeeze(2) for v in (block.modulation + modulation[:, :1]).chunk(6, dim=2)
                )
            return self.video_modulation[key]
        if self.time_precomputation is not None and self.time_precomputation.active is not None:
            return self.time_precomputation.active["fields"][block]
        return (block.modulation + modulation).chunk(6, dim=1)

    def refinement_context(self, op, sampler):
        if self.time_precomputation is None:
            return nullcontext()
        return self.time_precomputation.refinement(op, sampler)

    def _attention_io(self, expert, block, x, modulation, frequencies, *, video, prepared=None):
        fields = (
            self._modulation_fields(block, modulation, video=video)
            if prepared is None
            else prepared[1]
        )
        shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = fields
        norm = block.norm1 if video else block.self_attn_norm
        if self.fused:
            from oneflow_policy.infer.fastwam.kernels import norm_mod, paired_rms_rope, rms_rope

            normalized = norm_mod(x, shift, scale, norm.eps) if prepared is None else prepared[0]
            sa = block.self_attn
            qn, kn = sa.norm_q.native, sa.norm_k.native
            if self.paired_rope:
                q, k = paired_rms_rope(
                    sa.q(normalized),
                    sa.k(normalized),
                    qn.weight,
                    kn.weight,
                    qn.eps,
                    kn.eps,
                    frequencies,
                    sa.num_heads,
                    reuse_partner=self.reuse_rope_partner,
                )
            else:
                q = rms_rope(sa.q(normalized), qn.weight, qn.eps, frequencies, sa.num_heads)
                k = rms_rope(sa.k(normalized), kn.weight, kn.eps, frequencies, sa.num_heads)
        else:
            from openwam.model.video_backbone.wan.models.dit import rope_apply

            normalized = norm(x) * (1 + scale) + shift
            sa = block.self_attn
            frequency = frequencies.reshape(x.shape[1], 1, -1)
            q = rope_apply(sa.norm_q(sa.q(normalized)), frequency, sa.num_heads)
            k = rope_apply(sa.norm_k(sa.k(normalized)), frequency, sa.num_heads)
        return q, k, sa.v(normalized), (x, gate, mlp_shift, mlp_scale, mlp_gate)

    def _post(self, block, attention, post, context, mask, *, video, following=None):
        x, gate, shift, scale, mlp_gate = post
        n3, n2 = (block.norm3, block.norm2) if video else (block.context_attn_norm, block.ffn_norm)
        if self.fused:
            from oneflow_policy.infer.fastwam.kernels import (
                residual_norm,
                gate_residual,
                gate_norm_mod,
            )

            x, normalized = residual_norm(x, block.self_attn.o(attention), n3, gate=gate)
            crossed = block.cross_attn(normalized, context, ctx_mask=mask)
            x, normalized = residual_norm(x, crossed, n2, shift=shift, scale=scale)
            residual = block.ffn(normalized)
            if following is not None:
                shift, scale, eps = following
                return gate_norm_mod(x, residual, mlp_gate, shift, scale, eps)
            return gate_residual(x, residual, mlp_gate)
        x = block.gate(x, gate, block.self_attn.o(attention))
        x = x + block.cross_attn(n3(x), context, ctx_mask=mask)
        return block.gate(x, mlp_gate, block.ffn(n2(x) * (1 + scale) + shift))

    def _following(self, blocks, index, modulation, *, video):
        if not self.following_norm or index + 1 == len(blocks):
            return None
        block = blocks[index + 1]
        fields = self._modulation_fields(block, modulation, video=video)
        norm = block.norm1 if video else block.self_attn_norm
        return fields, norm.eps

    def _finish_block(self, block, attention, post, context, mask, following, *, video):
        result = self._post(
            block,
            attention,
            post,
            context,
            mask,
            video=video,
            following=None if following is None else (*following[0][:2], following[1]),
        )
        if following is None:
            return result, None
        value, normalized = result
        return value, (normalized, following[0])

    def _attend(self, q, k, v):
        heads = self.action.num_heads
        batch, length, channels = q.shape
        tensors = [
            x.reshape(batch, -1, heads, channels // heads).transpose(1, 2) for x in (q, k, v)
        ]
        return (
            F.scaled_dot_product_attention(*tensors)
            .transpose(1, 2)
            .reshape(batch, length, channels)
        )

    def _mix_action(self, q, k, v, pk, pv):
        if q.dtype == torch.bfloat16:
            from oneflow_policy.infer.fastwam.kernels import prefix_attention

            return prefix_attention(
                q, pk, pv, k, v, self.action.num_heads, key_tile=self.prefix_key_tile
            )
        return self._attend(
            q,
            torch.cat((pk.expand(len(q), -1, -1), k), 1),
            torch.cat((pv.expand(len(q), -1, -1), v), 1),
        )

    def _prepare_action(self, source, times, context, mask):
        state = self.action.prepare_state(
            source,
            times,
            context=context.expand(len(source), -1, -1),
            context_mask=mask.expand(len(source), -1),
        )
        return state.payload

    def _joint(self, frame, source, times, context, mask, retain_prefill):
        reset_packed(self.video.dit)
        reset_packed(self.action)
        origin = torch.cuda.current_stream()
        self.video_stream.wait_stream(origin)
        self.action_stream.wait_stream(origin)
        keys, values = [], []
        with torch.cuda.stream(self.video_stream):
            state = self.video.prepare(
                latents=frame,
                timestep=torch.zeros_like(times[:1]),
                context=context,
                context_mask=mask,
                fuse_vae_embedding_in_latents=True,
                num_clean_prefix_frames=1,
                force_per_token_t_mod=True,
                zero_clean_prefix_t_mod=True,
            )
            x = state.hidden_states
            prepared = None
            for i, block in enumerate(self.video.dit.blocks):
                q, k, v, post = self._pre(
                    self.video.dit,
                    block,
                    x,
                    state.time_mod,
                    state.rope_freqs,
                    video=True,
                    prepared=prepared,
                )
                keys.append(k)
                values.append(v)
                self.ready[i].record(self.video_stream)
                if i + 1 < len(self.video.dit.blocks):
                    following = self._following(
                        self.video.dit.blocks, i, state.time_mod, video=True
                    )
                    x, prepared = self._finish_block(
                        block,
                        self._attend(q, k, v),
                        post,
                        state.context,
                        state.context_mask,
                        following,
                        video=True,
                    )
        with torch.cuda.stream(self.action_stream):
            payload = self._prepare_action(source, times, context, mask)
            x = payload.x_action
            prepared = None
            for i, block in enumerate(self.action.blocks):
                q, k, v, post = self._pre(
                    self.action,
                    block,
                    x,
                    payload.t_mod,
                    payload.action_freqs,
                    video=False,
                    prepared=prepared,
                )
                self.action_stream.wait_event(self.ready[i])
                following = self._following(self.action.blocks, i, payload.t_mod, video=False)
                x, prepared = self._finish_block(
                    block,
                    self._mix_action(q, k, v, keys[i], values[i]),
                    post,
                    payload.context,
                    payload.context_mask,
                    following,
                    video=False,
                )
            result = self.action.action_decoder(x)
        origin.wait_stream(self.video_stream)
        origin.wait_stream(self.action_stream)
        return result, keys if retain_prefill else None, values if retain_prefill else None

    def _action(self, source, times, context, mask, keys, values):
        reset_packed(self.action)
        payload = self._prepare_action(source, times, context, mask)
        x = payload.x_action
        prepared = None
        for i, block in enumerate(self.action.blocks):
            q, k, v, post = self._pre(
                self.action,
                block,
                x,
                payload.t_mod,
                payload.action_freqs,
                video=False,
                prepared=prepared,
            )
            following = self._following(self.action.blocks, i, payload.t_mod, video=False)
            x, prepared = self._finish_block(
                block,
                self._mix_action(q, k, v, keys[i], values[i]),
                post,
                payload.context,
                payload.context_mask,
                following,
                video=False,
            )
        return self.action.action_decoder(x)

    def full(self, stages, videos, actions, indices):
        with self.lock:
            indices = (
                torch.arange(len(actions), device=actions.device) if indices is None else indices
            )
            common = dict(
                source=actions.to(self.dtype),
                times=stages.schedule[indices, 1].to(self.dtype),
                context=stages.condition["context"],
                mask=stages.condition["context_mask"],
            )
            if not stages.video_block_calls:
                output, keys, values = self.joint_graph(
                    frame=stages.ref, retain_prefill=stages.retain_prefill, **common
                )
                stages.video_block_calls = [(i, 1) for i in range(len(self.video.dit.blocks))]
                stages.kv = list(zip(keys, values)) if keys is not None else []
                stages.prefix_tokens = (stages.ref.shape[-2] // self.video.dit.patch_size[1]) * (
                    stages.ref.shape[-1] // self.video.dit.patch_size[2]
                )
            else:
                keys, values = zip(*stages.kv)
                output = self.action_graph(keys=list(keys), values=list(values), **common)
            stages.block_calls.extend((i, len(actions)) for i in range(len(self.action.blocks)))
            return torch.zeros_like(videos), output, {}

    def close(self):
        with self.lock:
            if self.closed:
                return
            torch.cuda.synchronize()
            if self.architecture.video_backbone.vae is self.image_vae.vae:
                self.architecture.video_backbone.vae = self.native_vae
            self.image_vae.close()
            for graph in (self.joint_graph, self.action_graph):
                graph.clear()
                graph.forward = None
            self.video = self.action = self.image_vae = None
            self.video_modulation.clear()
            self.ready.clear()
            self.video_stream = self.action_stream = None
            self.context_key = self.context_value = self.context_mask = None
            self.native_frequencies = self.frequency_metadata = None
            self.closed = True
