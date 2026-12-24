"""Dense single-GPU Wan execution with exact instruction-prefix K/V reuse.

The robot state token, all visual tokens, and all action tokens are computed on
every request. No residual/token reuse or adaptive refinement is performed.
"""

import threading

import torch

from oneflow_policy.infer.common.execution import GraphForward, PromptCache
from oneflow_policy.infer.common.wan import (
    ImageVAE,
    PackedQKV,
    reset_packed,
    view,
    fuse_image_norms,
)
from oneflow_policy.infer.common.wan_execution import (
    NativeGuard,
    prefix_view,
    install_state_plan,
    CleanTimeProjection,
    TunedFFN,
    TunedLinear,
    tuned_linear,
)
from oneflow_policy.core.alignment import align_trajectory
from oneflow_policy.core.scan import AffineScan
from oneflow_policy.core.state import tensor_signature
from oneflow_policy.samplers.oneflow import update_trajectory


class FastWAMDeepEngine:
    """Native action-only geometry, with serial or layerwise pipelined graphs."""

    def __init__(
        self,
        model,
        *,
        pipeline=False,
        ops=False,
        reference=False,
        full_request=False,
        prefix_attention=False,
        tune_gemm=False,
        fast_guard=False,
        compact_prefix=False,
        image_preprocess=False,
        paired_rope=True,
        tune_video_linear=True,
        tune_prefix_attention=True,
        fuse_following_norm=True,
        policy=None,
    ):
        if model.proprio_encoder is None:
            raise ValueError("Released RoboTwin FastWAM requires a fresh proprio token")
        if next(model.parameters()).device != torch.device("cuda:0"):
            raise ValueError("Deep engine expects exactly one visible GPU and native cuda:0 model")
        self.model, self.pipeline = model, pipeline
        self.dtype = model.torch_dtype
        self.paired_rope = paired_rope and ops and self.dtype == torch.bfloat16
        from oneflow_policy.infer.fastwam.profile import hardware_profile

        self.hardware = hardware_profile(next(model.parameters()).device)
        tuned_bf16 = tune_gemm and ops and self.dtype == torch.bfloat16
        self.following_norm = fuse_following_norm and tuned_bf16 and self.hardware.following_norm
        self.prefix_key_tile = self.hardware.prefix_key_tile if tune_prefix_attention else 64
        self._image_attention = tuned_bf16 and self.hardware.image_attention
        self.native_modules = (
            model.video_expert,
            model.action_expert,
            model.vae,
            model.text_encoder,
            model.proprio_encoder,
        )
        self.guard = NativeGuard(self.native_modules, fast=fast_guard)
        self.lock = threading.RLock()
        self.reference = reference
        self.full_request = full_request
        self.prefix_attention = prefix_attention
        if compact_prefix and (not ops or model.torch_dtype != torch.bfloat16):
            raise ValueError("Prefix multiplicity compaction requires the fused BF16 path")
        if tune_gemm and (not ops or model.torch_dtype != torch.bfloat16):
            raise ValueError("FFN tuning requires the fused BF16 native Wan path")
        if prefix_attention and (not pipeline or not ops):
            raise ValueError("Prefix attention requires the fused dense pipeline")
        if full_request and not pipeline:
            raise ValueError("Full request capture requires the dense layer pipeline")
        if reference and (pipeline or ops):
            raise ValueError("Native reference has no pipeline or fused operators")
        self.local = view(model)
        self.video = (
            model.video_expert
            if reference
            else prefix_view(
                model.video_expert, pack=model.torch_dtype == torch.bfloat16, compact=compact_prefix
            )
        )
        self.action = (
            model.action_expert
            if reference
            else prefix_view(model.action_expert, compact=compact_prefix)
        )
        self.local.video_expert, self.local.action_expert = self.video, self.action
        self.local.mot = view(model.mot)
        self.local.mot.mixtures = torch.nn.ModuleDict({"video": self.video, "action": self.action})
        self._guard_thread = None
        self.image_vae = ImageVAE(
            model.vae, guard_is_valid=lambda: self._guard_thread == threading.get_ident()
        )
        self.ops = ops
        self.video_modulation = {}
        if ops:
            self.video.time_embedding = CleanTimeProjection(self.video.time_embedding)
            self.video.time_projection = CleanTimeProjection(self.video.time_projection)
            fuse_image_norms(self.image_vae.vae.model)
            install_state_plan(self.video)
            install_state_plan(self.action)
            if tune_gemm:
                for block in self.video.blocks[:-1]:
                    block.ffn = TunedFFN(block.ffn)
                    if tune_video_linear:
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
            self.local.mot._build_expert_attention_io = self._attention_io
            self.local.mot._apply_expert_post_block_tensor = self._post_block
        self.original = dict(
            prompt=model.encode_prompt,
            prefill=model.mot.prefill_video_cache_tensor,
            action=model._denoise_action_with_video_cache,
            vae=model.vae,
            infer=model.infer_action,
            video=model.video_expert,
        )
        self.gpu_image = self.image_policy = self.original_image = None
        if policy is None:
            policy_ref = getattr(model, "_oneflow_policy", None)
            policy = policy_ref() if callable(policy_ref) else None
        if (
            image_preprocess
            and policy is not None
            and (
                type(policy).__name__ == "WorldActionRobotWinPolicy"
                and policy.model is model
                and type(policy).__module__.startswith("experiments.robotwin.fastwam_policy.")
            )
        ):
            from oneflow_policy.infer.fastwam.image import GPUImageComposer

            self.image_policy = policy
            self.original_image = policy._build_robotwin_image_tensor
            self.gpu_image = GPUImageComposer(self.original_image, model.device, self.dtype)
        self.cache = PromptCache(self.original["prompt"], (model.text_encoder,))
        self.video_graph = GraphForward(self._prefill)
        self.action_graph = GraphForward(self._action)
        from oneflow_policy.infer.common.shapes import ShapeGraphForward

        self.joint_graph = ShapeGraphForward(self._joint, stages=lambda kw: len(kw["source"]))
        self.request_graph = GraphForward(self._request)
        self.schedule_key = self.schedule = self.full_scan = self.history_signature = None
        self.full_scale = (
            tuple(x.to("cuda:0") if isinstance(x, torch.Tensor) else x for x in model.vae.scale)
            if full_request
            else None
        )
        self.video_stream, self.action_stream = torch.cuda.Stream(), torch.cuda.Stream()
        self.ready = [torch.cuda.Event() for _ in self.video.blocks]
        self.installed = False
        self.closed = False
        self.mask_geometry = None
        self._primed_prompt_key = None
        self._primed_context = None
        self._primed_mask = None

    def set_graph_pool(self, pool):
        # Requests replay these graphs sequentially. Returned values are cloned
        # out of graph-owned memory before another graph uses the shared pool.
        for graph in (
            self.video_graph,
            self.action_graph,
            self.joint_graph,
            self.request_graph,
            self.image_vae.graph,
        ):
            graph.clear()
            graph.pool = pool

    @torch.no_grad()
    def encode_prompt(self, prompt, *, guarded=False):
        with self.lock:
            if self.closed:
                raise RuntimeError("Deep engine is closed")
            return self._encode_prompt(prompt, guarded=guarded)

    def _prime_context(self, context, mask, *, prompt_key=None, force=False):
        if self.reference:
            return
        if (
            context.ndim != 3
            or context.shape[0] != 1
            or mask.ndim != 2
            or mask.shape != context.shape[:2]
        ):
            raise ValueError("One native instruction context is required")
        primed_key = getattr(self, "_primed_prompt_key", None)
        if not force and prompt_key is not None and primed_key == prompt_key:
            return
        primed_context = getattr(self, "_primed_context", None)
        primed_mask = getattr(self, "_primed_mask", None)
        if (
            not force
            and primed_context is not None
            and primed_mask is not None
            and context.shape == primed_context.shape
            and context.dtype == primed_context.dtype
            and context.device == primed_context.device
            and mask.shape == primed_mask.shape
            and mask.dtype == primed_mask.dtype
            and mask.device == primed_mask.device
            and torch.equal(context, primed_context)
            and torch.equal(mask, primed_mask)
        ):
            if prompt_key is not None:
                self._primed_prompt_key = prompt_key
            return
        self._primed_prompt_key = None
        self._primed_context = None
        self._primed_mask = None
        valid = mask[0].nonzero().flatten()
        for expert in (self.video, self.action):
            expert.text_embedding.prime(context, valid)
            embedded = expert.text_embedding.prefix
            for block in expert.blocks:
                block.cross_attn.prime(embedded, expert.text_embedding.counts)
        self.video_graph.clear()
        self.action_graph.clear()
        self.joint_graph.clear()
        self.request_graph.clear()
        self._primed_context = context.detach().clone()
        self._primed_mask = mask.detach().clone()
        self._primed_prompt_key = prompt_key

    def _encode_prompt(self, prompt, *, guarded=False):
        previous = self.cache.misses
        identity = (id(self.model.tokenizer), self.model.device, self.model.torch_dtype)
        if guarded and isinstance(prompt, str) and self.cache.key == (prompt, identity):
            self.cache.hits += 1
            context, mask = (x.clone() for x in self.cache.output)
        else:
            context, mask = self.cache(prompt, identity=identity)
        self._prime_context(
            context,
            mask,
            prompt_key=self.cache.key,
            force=self.cache.misses != previous,
        )
        return context, mask

    def _prefill(self, **kw):
        from fastwam.models.wan22.wan_video_dit import flash_attention

        reset_packed(self.video)
        mot = self.local.mot
        if self.video.text_embedding.plan is not None:
            # Serial video.prepare ran outside this graph. Recompute its state
            # projections from the refreshed graph input instead of capturing
            # a previous request's externally allocated projection tensors.
            self.video.text_embedding.plan(kw["video_context"][:, -1:])
        x, keys, values = kw["video_tokens"], [], []
        for index, block in enumerate(self.video.blocks):
            q, k, v, residual, gate, shift, scale, ffn_gate, _ = mot._build_expert_attention_io(
                self.video, block, x, kw["video_freqs"], kw["video_t_mod"]
            )
            keys.append(k)
            values.append(v)
            if index + 1 < len(self.video.blocks):
                mixed = flash_attention(q, k, v, mot.num_heads, ctx_mask=None)
                x = mot._apply_expert_post_block_tensor(
                    block,
                    residual,
                    mixed,
                    gate,
                    shift,
                    scale,
                    ffn_gate,
                    kw["video_context"],
                    kw["video_context_mask"],
                )
        return keys, values

    def prefill(self, **kw):
        if self.reference:
            return self.local.mot.prefill_video_cache_tensor(**kw)
        if kw["video_attention_mask"] is not None and not bool(kw["video_attention_mask"].all()):
            raise ValueError("Single-frame prefill requires dense visual attention")
        kw["video_attention_mask"] = None
        return self.video_graph(**kw)

    def _action(self, **kw):
        reset_packed(self.action)
        mot = self.local.mot
        x, _, modulation, conditioning, mask, freqs = self.action.prepare(
            action_tokens=kw["latents_action"],
            timestep=kw["timestep_action"],
            context=kw["context"],
            context_mask=kw["context_mask"],
        )
        for index, block in enumerate(self.action.blocks):
            q, k, v, residual, gate, shift, scale, ffn_gate, _ = mot._build_expert_attention_io(
                self.action, block, x, freqs, modulation
            )
            mixed = self._mix_action(
                q, k, v, kw["video_cache_k"][index], kw["video_cache_v"][index]
            )
            x = mot._apply_expert_post_block_tensor(
                block, residual, mixed, gate, shift, scale, ffn_gate, conditioning, mask
            )
        return self.action.post(x)

    def _mix_action(self, q, k, v, prefix_k, prefix_v):
        if self.prefix_attention and len(q) > 1 and q.shape[1] == 32 and q.dtype == torch.bfloat16:
            from oneflow_policy.infer.fastwam.kernels import prefix_attention

            return prefix_attention(
                q,
                prefix_k,
                prefix_v,
                k,
                v,
                self.local.mot.num_heads,
                key_tile=self.prefix_key_tile,
            )
        from fastwam.models.wan22.wan_video_dit import flash_attention

        batch = len(q)
        return flash_attention(
            q,
            torch.cat((prefix_k.expand(batch, -1, -1), k), 1),
            torch.cat((prefix_v.expand(batch, -1, -1), v), 1),
            self.local.mot.num_heads,
            ctx_mask=None,
        )

    def action_forward(self, **kw):
        if self.reference:
            batch = len(kw["latents_action"])
            kw["context"] = kw["context"].expand(batch, -1, -1)
            kw["context_mask"] = kw["context_mask"].expand(batch, -1)
            kw["video_cache_k"] = [x.expand(batch, -1, -1) for x in kw["video_cache_k"]]
            kw["video_cache_v"] = [x.expand(batch, -1, -1) for x in kw["video_cache_v"]]
            return self.local._denoise_action_with_video_cache(**kw)
        if kw["action_attention_mask"] is not None and not bool(kw["action_attention_mask"].all()):
            raise ValueError("Single-frame action attention must be fully allowed")
        kw["action_attention_mask"] = None
        return self.action_graph(**kw)

    def _modulation_fields(self, expert, block, modulation):
        if expert is self.video:
            cached = self.video_modulation.get(block)
            signature = (modulation.shape, modulation.dtype, modulation.device)
            if cached is None or cached[0] != signature:
                if not torch.equal(modulation, modulation[:, :1].expand_as(modulation)):
                    raise ValueError(
                        "Current-frame time modulation must be shared across observation positions"
                    )
                cached = signature, self.local.mot._split_modulation(block, modulation[:, :1])
                self.video_modulation[block] = cached
            return cached[1]
        else:
            return self.local.mot._split_modulation(block, modulation)

    def _attention_io(self, expert, block, x, freqs, modulation, *, prepared=None):
        from oneflow_policy.infer.fastwam.kernels import norm_mod, rms_rope, paired_rms_rope

        if prepared is None:
            fields = self._modulation_fields(expert, block, modulation)
            normalized = norm_mod(x, fields[0], fields[1], block.norm1.eps)
        else:
            normalized, fields = prepared
        shift, scale, gate, ffn_shift, ffn_scale, ffn_gate = fields
        q_norm = block.self_attn.norm_q.native
        k_norm = block.self_attn.norm_k.native
        if self.paired_rope:
            q, k = getattr(self, "rotary", paired_rms_rope)(
                block.self_attn.q(normalized),
                block.self_attn.k(normalized),
                q_norm.weight,
                k_norm.weight,
                q_norm.eps,
                k_norm.eps,
                freqs,
                block.num_heads,
            )
        else:
            q = rms_rope(
                block.self_attn.q(normalized), q_norm.weight, q_norm.eps, freqs, block.num_heads
            )
            k = rms_rope(
                block.self_attn.k(normalized), k_norm.weight, k_norm.eps, freqs, block.num_heads
            )
        v = block.self_attn.v(normalized)
        return q, k, v, x, gate, ffn_shift, ffn_scale, ffn_gate, False

    def _post_block(
        self,
        block,
        residual_x,
        mixed_attn_out,
        gate_msa,
        shift_mlp,
        scale_mlp,
        gate_mlp,
        context,
        context_mask,
        *,
        following=None,
    ):
        from oneflow_policy.infer.fastwam.kernels import residual_norm, gate_residual, gate_norm_mod

        x, normalized = residual_norm(
            residual_x, block.self_attn.o(mixed_attn_out), block.norm3, gate=gate_msa
        )
        cross = block.cross_attn(normalized, context, ctx_mask=context_mask.unsqueeze(1))
        x, expanded = residual_norm(x, cross, block.norm2, shift=shift_mlp, scale=scale_mlp)
        residual = block.ffn(expanded)
        if following is not None:
            shift, scale, eps = following
            return gate_norm_mod(x, residual, gate_mlp, shift, scale, eps)
        return gate_residual(x, residual, gate_mlp)

    def _joint(self, first_frame, source, timestep, context, context_mask, video_mask, action_mask):
        """Release each video layer's K/V before its attention/FFN finishes."""
        from fastwam.models.wan22.wan_video_dit import flash_attention

        if action_mask is not None:
            raise ValueError("The dense graph requires a mask verified at the request boundary")

        reset_packed(self.video)
        reset_packed(self.action)
        mot = self.local.mot
        origin = torch.cuda.current_stream()
        self.video_stream.wait_stream(origin)
        self.action_stream.wait_stream(origin)
        keys, values = [], []
        # N1 keeps the old plan; parallel H32 stage batches use the fused boundary.
        following_norm = self.following_norm and len(source) > 1 and source.shape[1] == 32
        with torch.cuda.stream(self.video_stream):
            pre = self.video.prepare(
                x=first_frame,
                timestep=torch.zeros_like(timestep[:1]),
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=self.video.fuse_vae_embedding_in_latents,
            )
            x, _, modulation, conditioning, mask, freqs = pre[:6]
            # Only the immediately following layer consumes this fresh request value.
            prepared = None
            for index, block in enumerate(self.video.blocks):
                if following_norm:
                    io = self._attention_io(
                        self.video, block, x, freqs, modulation, prepared=prepared
                    )
                else:
                    io = mot._build_expert_attention_io(self.video, block, x, freqs, modulation)
                q, k, v, residual, gate, shift, scale, ffn_gate, _ = io
                keys.append(k)
                values.append(v)
                self.ready[index].record(self.video_stream)
                # The last layer's post-block result has no consumer: cached
                # K/V above is the sole output of observation prefill.
                if index + 1 < len(self.video.blocks):
                    mixed = flash_attention(q, k, v, mot.num_heads, ctx_mask=video_mask)
                    if following_norm:
                        following = self.video.blocks[index + 1]
                        fields = self._modulation_fields(self.video, following, modulation)
                        x, normalized = self._post_block(
                            block,
                            residual,
                            mixed,
                            gate,
                            shift,
                            scale,
                            ffn_gate,
                            conditioning,
                            mask,
                            following=(fields[0], fields[1], following.norm1.eps),
                        )
                        prepared = normalized, fields
                    else:
                        x = mot._apply_expert_post_block_tensor(
                            block, residual, mixed, gate, shift, scale, ffn_gate, conditioning, mask
                        )
        with torch.cuda.stream(self.action_stream):
            x, _, modulation, conditioning, mask, freqs = self.action.prepare(
                action_tokens=source, timestep=timestep, context=context, context_mask=context_mask
            )
            prepared = None
            for index, block in enumerate(self.action.blocks):
                if following_norm:
                    io = self._attention_io(
                        self.action, block, x, freqs, modulation, prepared=prepared
                    )
                else:
                    io = mot._build_expert_attention_io(self.action, block, x, freqs, modulation)
                q, k, v, residual, gate, shift, scale, ffn_gate, _ = io
                self.action_stream.wait_event(self.ready[index])
                mixed = self._mix_action(q, k, v, keys[index], values[index])
                if following_norm and index + 1 < len(self.action.blocks):
                    following = self.action.blocks[index + 1]
                    fields = self._modulation_fields(self.action, following, modulation)
                    x, normalized = self._post_block(
                        block,
                        residual,
                        mixed,
                        gate,
                        shift,
                        scale,
                        ffn_gate,
                        conditioning,
                        mask,
                        following=(fields[0], fields[1], following.norm1.eps),
                    )
                    prepared = normalized, fields
                else:
                    x = mot._apply_expert_post_block_tensor(
                        block, residual, mixed, gate, shift, scale, ffn_gate, conditioning, mask
                    )
            result = self.action.post(x)
        origin.wait_stream(self.video_stream)
        origin.wait_stream(self.action_stream)
        return result

    def _request(
        self,
        image,
        proprio,
        context,
        context_mask,
        source,
        history,
        times,
        deltas,
        parallel,
        advance=8,
    ):
        encode_image = self.image_vae.original
        if (
            parallel
            and getattr(self, "_image_attention", False)
            and source.shape[-2] == 32
            and advance == 8
        ):
            encode_image = self.image_vae.encode_attention
        frame = encode_image(image.unsqueeze(2), self.full_scale)
        context, mask = self.model._append_proprio_to_context(
            context=context, context_mask=context_mask, proprio=proprio
        )
        if parallel:
            remaining, _, _ = self.full_scan.tensors(source)
            candidates = align_trajectory(
                history,
                source,
                remaining,
                advance,
                source.shape[1],
                dtype=self.full_scan.dtype,
                check_remaining=False,
            )
            velocity = (
                self._joint(
                    frame,
                    candidates[:-1].flatten(0, 1).to(self.dtype),
                    times.to(self.dtype),
                    context,
                    mask,
                    None,
                    None,
                )
                .to(source.dtype)
                .unsqueeze(1)
            )
            nodes = update_trajectory(
                self.full_scan, candidates, velocity, "affine", velocity_sign=-1, check_finite=False
            )
            return nodes, candidates, velocity
        velocity = self._joint(frame, source, times, context, mask, None, None)
        return self.model.infer_action_scheduler.step(velocity, deltas[0], source), velocity

    def _schedule(self, source, steps, parallel, shift):
        scheduler = self.model.infer_action_scheduler
        sampler = getattr(self.model, "_oneflow_sampler", None)
        protocol = getattr(getattr(sampler, "config", None), "protocol", "native_delta")
        scan_dtype = getattr(sampler, "scan_dtype", source.dtype)
        key = (
            protocol,
            scan_dtype,
            source.shape,
            source.dtype,
            source.device,
            steps,
            parallel,
            shift,
            id(scheduler),
            scheduler.num_train_timesteps,
            scheduler.shift,
            self.model.torch_dtype,
        )
        if key != self.schedule_key:
            self.schedule = self.model.infer_action_scheduler.build_inference_schedule(
                num_inference_steps=steps,
                device=source.device,
                dtype=self.model.torch_dtype,
                shift_override=shift,
            )
            times, deltas = self.schedule
            self.history_signature = (
                tensor_signature(source),
                tuple(times.tolist()),
                tuple(deltas.tolist()),
            )
            if parallel:
                from oneflow_policy.backends.fastwam import action_sigma_grid

                sigmas = action_sigma_grid(
                    times, deltas, self.model.infer_action_scheduler, protocol=protocol
                )
                self.full_scan = AffineScan(sigmas, dtype=scan_dtype)
                self.full_scan.tensors(source)
            self.request_graph.clear()
            self.schedule_key = key
        return self.schedule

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
        with self.lock:
            if self.closed:
                raise RuntimeError("Deep engine is closed")
            self.guard.check()
            if (
                self.model.video_expert is not self.native_modules[0]
                or self.model.action_expert is not self.native_modules[1]
                or self.model.vae is not self.native_modules[2]
                and self.model.vae is not self.image_vae.vae
                or self.model.text_encoder is not self.native_modules[3]
                or self.model.proprio_encoder is not self.native_modules[4]
                or self.model.torch_dtype != self.dtype
            ):
                raise RuntimeError("Native components changed; rebuild the deep engine")
            sampler = getattr(self.model, "_oneflow_sampler", None)
            parallel = sampler is not None and sampler.config.method == "oneflow"
            steps = num_inference_steps
            if (
                (type(steps) is not int or steps < 2 if parallel else steps != 1)
                or compile_action_infer
                or parallel
                and sampler.config.steps != steps
            ):
                raise ValueError("Dense engine supports native N=1 and OneFlow N>=2")
            if sampler is not None and (
                sampler.config.expected_model_dtype != str(self.dtype).removeprefix("torch.")
                or not parallel
                and sampler.config.noise_coupling != "none"
            ):
                raise ValueError(
                    "Native N1 uses fresh noise; the sampler and model precision must match"
                )
            if float(text_cfg_scale) != 1.0 or tiled:
                raise ValueError(
                    "Dense single-step pipeline requires CFG=1 and untiled image encoding"
                )
            if action_horizon != 32 or self.model.action_expert.action_dim != 14 or proprio is None:
                raise ValueError("Fast-WAM deep engine requires H32/D14 and a fresh robot state")
            use_prompt = prompt is not None
            use_context = context is not None or context_mask is not None
            if use_prompt == use_context:
                raise ValueError("Provide either `prompt` or both `context` and `context_mask`.")
            if use_context and (context is None or context_mask is None):
                raise ValueError("`context` and `context_mask` must both be provided.")
            model = self.model
            image = input_image.to(model.device, dtype=model.torch_dtype)
            if image.ndim == 3:
                image = image.unsqueeze(0)
            if image.ndim != 4 or image.shape[:2] != (1, 3):
                raise ValueError("Native FastWAM image must be [1,3,H,W] or [3,H,W]")
            saved_state = None
            if sampler is not None:
                saved_gen = sampler._noise_generator
                saved_state = (
                    saved_gen,
                    sampler._noise_key,
                    None if saved_gen is None else saved_gen.get_state(),
                    sampler.history,
                    sampler.signature,
                    sampler.last_metrics,
                )
            try:
                if sampler is not None:
                    generator = sampler.action_noise_generator(seed, rand_device)
                else:
                    generator = (
                        None
                        if seed is None
                        else torch.Generator(device=rand_device).manual_seed(int(seed))
                    )
                source = torch.randn(
                    (1, action_horizon, model.action_expert.action_dim),
                    generator=generator,
                    device=rand_device,
                    dtype=torch.float32,
                )
                accumulation_dtype = sampler.action_dtype if parallel else model.torch_dtype
                source = source.to(model.device, dtype=model.torch_dtype).to(accumulation_dtype)
                times, deltas = self._schedule(source, steps, parallel, sigma_shift)
                warm = (
                    parallel
                    and sampler.history is not None
                    and sampler.signature == self.history_signature
                )

                def resolve_context():
                    if use_prompt:
                        return self.encode_prompt(prompt, guarded=True)
                    ctx = context.unsqueeze(0) if context.ndim == 2 else context
                    msk = context_mask.unsqueeze(0) if context_mask.ndim == 1 else context_mask
                    ctx = ctx.to(device=model.device, dtype=self.dtype, non_blocking=True)
                    msk = msk.to(device=model.device, dtype=torch.bool, non_blocking=True)
                    self._prime_context(ctx, msk)
                    return ctx, msk

                # The first ordinary request verifies native dense-mask geometry.
                if self.full_request and self.mask_geometry is not None and (warm or not parallel):
                    ctx, mask = resolve_context()
                    proprio_t = proprio.reshape(1, -1).to(model.device, dtype=self.dtype)
                    values = self.request_graph(
                        image=image,
                        proprio=proprio_t,
                        context=ctx,
                        context_mask=mask,
                        source=source,
                        history=sampler.history if parallel else None,
                        times=times,
                        deltas=deltas,
                        parallel=parallel,
                        advance=sampler.config.advance if parallel else 8,
                    )
                    # One CPU transfer audits the original candidates, velocity and
                    # result. Commit follows the same successful-finite condition.
                    audit = torch.cat([x.flatten() for x in values]).detach().cpu()
                    if not bool(torch.isfinite(audit).all()):
                        raise ValueError(
                            "Nonfinite sampler input or model output; state not committed"
                        )
                    if parallel:
                        sampler.history = values[0].detach()
                        sampler.signature = self.history_signature
                        sampler.last_metrics = dict(
                            cold=False, action_forward_calls=1, action_rows=steps
                        )
                        action = audit[: values[0].numel()].reshape(values[0].shape)[-1, 0]
                        return {"action": action.to(dtype=torch.float32).clone()}
                    if sampler is not None:
                        sampler.last_metrics = dict(
                            cold=True, action_forward_calls=1, action_rows=1
                        )
                    action = audit[: values[0].numel()].reshape(values[0].shape)[0]
                    return {"action": action.to(dtype=torch.float32).clone()}
                self._guard_thread = threading.get_ident()
                try:
                    first_frame = model._encode_input_image_latents_tensor(
                        input_image=image, tiled=False
                    )
                finally:
                    self._guard_thread = None
                ctx, mask = resolve_context()
                proprio_t = proprio.reshape(1, -1).to(model.device, dtype=model.torch_dtype)
                ctx, mask = model._append_proprio_to_context(
                    context=ctx, context_mask=mask, proprio=proprio_t
                )
                context = ctx
                frames, height, width = first_frame.shape[2:]
                patch = model.video_expert.patch_size
                video_length = (frames // patch[0]) * (height // patch[1]) * (width // patch[2])
                geometry = (tuple(first_frame.shape), source.shape[1])
                if geometry != self.mask_geometry:
                    full_mask = model._build_mot_attention_mask(
                        video_seq_len=video_length,
                        action_seq_len=source.shape[1],
                        video_tokens_per_frame=video_length,
                        device=source.device,
                    )
                    if not bool(full_mask[:video_length, :video_length].all()) or not bool(
                        full_mask[video_length:].all()
                    ):
                        raise ValueError(
                            "Single-frame pipeline needs the verified dense visual/action mask"
                        )
                    self.mask_geometry = geometry
                    self.video_mask = (
                        full_mask[:video_length, :video_length] if self.reference else None
                    )
                    self.action_mask = full_mask[video_length:] if self.reference else None
                if not self.pipeline:
                    pre = self.video.prepare(
                        x=first_frame,
                        timestep=torch.zeros_like(times[:1]).to(model.torch_dtype),
                        context=context,
                        context_mask=mask,
                        action=None,
                        fuse_vae_embedding_in_latents=self.video.fuse_vae_embedding_in_latents,
                    )
                    keys, values = self.prefill(
                        video_tokens=pre[0],
                        video_freqs=pre[5],
                        video_t_mod=pre[2],
                        video_context=pre[3],
                        video_context_mask=pre[4],
                        video_attention_mask=self.video_mask,
                    )

                def velocity(actions, timestep):
                    actions = actions.to(model.torch_dtype)
                    timestep = timestep.to(model.torch_dtype)
                    if self.pipeline:
                        value = self.joint_graph(
                            first_frame=first_frame,
                            source=actions,
                            timestep=timestep,
                            context=context,
                            context_mask=mask,
                            video_mask=None,
                            action_mask=None,
                        )
                    else:
                        value = self.action_forward(
                            latents_action=actions,
                            timestep_action=timestep,
                            context=context,
                            context_mask=mask,
                            video_cache_k=keys,
                            video_cache_v=values,
                            action_attention_mask=self.action_mask,
                        )
                    return value.to(source.dtype) if parallel else value

                from oneflow_policy.backends.fastwam import StreamingSampler

                if parallel:
                    # The configured source, schedule, alignment and scan are
                    # owned by the existing OneFlow core. Only velocity dispatch
                    # changes; a warm request evaluates all configured stage rows once.
                    action = sampler.sample(
                        source, times, deltas, velocity, model.infer_action_scheduler
                    )
                else:
                    action = StreamingSampler.sequential(
                        source, times, deltas, velocity, model.infer_action_scheduler
                    )[-1]
                    if sampler is not None:
                        sampler.last_metrics = dict(
                            cold=True, action_forward_calls=1, action_rows=1
                        )
                return {"action": action[0].detach().to("cpu", dtype=torch.float32)}
            except BaseException:
                if saved_state is not None:
                    gen, key, gen_state, history, signature, metrics = saved_state
                    sampler._noise_generator = gen
                    sampler._noise_key = key
                    if gen is not None and gen_state is not None:
                        gen.set_state(gen_state)
                    sampler.history = history
                    sampler.signature = signature
                    sampler.last_metrics = metrics
                raise

    def install(self):
        if self.closed:
            raise RuntimeError("Deep engine is closed")
        self.installed = True
        try:
            self.model.encode_prompt = self.encode_prompt
            if not self.reference:
                self.model.vae = self.image_vae.vae
            self.model.infer_action = self.infer_action
            if self.gpu_image is not None:
                self.image_policy._build_robotwin_image_tensor = self.gpu_image
        except BaseException:
            self.uninstall()
            raise

    def uninstall(self):
        if self.installed:
            if self.gpu_image is not None:
                self.image_policy._build_robotwin_image_tensor = self.original_image
            self.model.encode_prompt = self.original["prompt"]
            self.model.vae = self.original["vae"]
            self.model.video_expert = self.original["video"]
            self.model.infer_action = self.original["infer"]
            self.model.mot.prefill_video_cache_tensor = self.original["prefill"]
            self.model._denoise_action_with_video_cache = self.original["action"]
            self.installed = False

    def close(self):
        with self.lock:
            if self.closed:
                return
            torch.cuda.synchronize()
            self.uninstall()
            for graph in (
                self.video_graph,
                self.action_graph,
                self.joint_graph,
                self.request_graph,
            ):
                graph.clear()
                graph.forward = None
            self.image_vae.close()
            if self.gpu_image is not None:
                self.gpu_image.close()
            self.gpu_image = self.image_policy = self.original_image = None
            self.cache.clear()
            self._primed_prompt_key = self._primed_context = self._primed_mask = None
            # Break bound-method cycles and release packed projections/prefixes
            # promptly when repeatedly switching between native and acceleration.
            self.local.mot._build_expert_attention_io = None
            self.local.mot._apply_expert_post_block_tensor = None
            self.local = self.video = self.action = self.image_vae = None
            self.full_scale = self.schedule = self.full_scan = self.history_signature = None
            self.video_modulation.clear()
            self.ready.clear()
            self.video_stream = self.action_stream = None
            self.closed = True
