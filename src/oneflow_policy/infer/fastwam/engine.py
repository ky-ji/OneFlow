"""fastwam model-specific inference engine factory."""

import torch
from oneflow_policy.infer.common.execution import (
    BranchEngine,
    GraphForward,
    Operator,
    PromptCache,
    _module_signature,
)
from oneflow_policy.infer.common.projections import _replica, _view, _wam_condition_view


def fastwam_engine(model, devices, *, mode="cuda_graph"):
    """Replicate the action expert; prefilled video K/V is broadcast per request."""
    primary = torch.device(devices[0])
    if mode == "model_fused" and len(devices) != 1:
        raise ValueError("Model-specific operators are validated on one GPU")

    def factory(device):
        local = _view(model)
        native_action = _replica(model.action_expert, device, primary)
        if mode == "model_fused":
            from oneflow_policy.infer.common.wan import wan_operator_view

            action = wan_operator_view(native_action)
        else:
            action = native_action
        local.action_expert = _wam_condition_view(action)
        mot = _view(model.mot)
        # This native forward only reads the action expert and video K/V.
        mot.mixtures = torch.nn.ModuleDict({"action": local.action_expert})
        local.mot = mot
        local.device = device

        def forward(actions, times, context, context_mask, keys, values, mask):
            if mode == "model_fused":
                from oneflow_policy.infer.common.wan import reset_packed

                reset_packed(local.action_expert)
            if context.shape[0] != 1:
                raise ValueError("FastWAM conditioning must identify one observation")
            batch = len(actions)
            return local._denoise_action_with_video_cache(
                latents_action=actions,
                timestep_action=times,
                context=context.expand(batch, -1, -1),
                context_mask=context_mask.expand(batch, -1),
                video_cache_k=[k.expand(batch, *k.shape[1:]) for k in keys],
                video_cache_v=[v.expand(batch, *v.shape[1:]) for v in values],
                action_attention_mask=mask,
            )

        return Operator(forward, (native_action,))

    engine = BranchEngine(
        factory,
        devices,
        shard=("actions", "times"),
        mode="cuda_graph" if mode == "model_fused" else mode,
    )
    original = model.encode_prompt
    cache = PromptCache(original, (model.text_encoder,))

    def encode(prompt):
        return cache(prompt, identity=(id(model.tokenizer), model.device, model.torch_dtype))

    def restore():
        if model.encode_prompt is encode:
            model.encode_prompt = original
        cache.clear()

    engine.encode_prompt, engine.original_encode_prompt = encode, original
    engine.prompt_cache, engine.on_close = cache, restore
    engine.operator_design = dict(
        mode=mode,
        layers=len(model.action_expert.blocks),
        action_hidden=model.action_expert.blocks[0].norm1.normalized_shape,
        fusion="Wan RMSNorm cast order, packed action QKV, observation prefill graph, single-frame causal Conv2D VAE, prompt cache"
        if mode == "model_fused"
        else "prompt cache and shared conditioning",
    )
    if mode == "model_fused":
        from oneflow_policy.infer.common.wan import ImageVAE, wan_operator_view

        engine.image_vae = ImageVAE(model.vae)
        video = wan_operator_view(model.video_expert, pack=False)  # FP32 memory budget
        driver = _view(model.mot)
        driver.mixtures = torch.nn.ModuleDict({"video": video})
        video_guard = _module_signature((model.video_expert,))
        graph = GraphForward(driver.prefill_video_cache_tensor)

        def prefill(**kwargs):
            if _module_signature((model.video_expert,)) != video_guard:
                raise RuntimeError("Video expert changed; rebuild prefill graph")
            return graph(**kwargs)

        engine.prefill_video_cache_tensor = prefill
        original_prefill = model.mot.prefill_video_cache_tensor
        original_vae = model.vae

        def restore_all():
            restore()
            if model.mot.prefill_video_cache_tensor is prefill:
                model.mot.prefill_video_cache_tensor = original_prefill
            if model.vae is engine.image_vae.vae:
                model.vae = original_vae
            engine.image_vae.close()
            graph.clear()

        engine.on_close = restore_all
    return engine
