"""Fresh condition/VAE overlap; no diagnostic imports or external plans."""

import threading
import torch


def install(engine, model):
    from oneflow_policy.infer.common.execution import GraphForward

    assert engine.gpu_image is not None and engine.full_request and engine._image_attention
    local = threading.local()
    stats = dict(submitted=0, consumed=0, unused=0, condition_calls=0, contracted=False)
    original_graph = engine.request_graph
    original_request = original_graph.forward
    original_append = model._append_proprio_to_context
    vae_stream = torch.cuda.Stream()
    encode_graph = GraphForward(
        lambda pixels: engine.image_vae.encode_attention(pixels.unsqueeze(2), engine.full_scale)
    )

    def prepare_condition(proprio, context, context_mask):
        combined, mask = original_append(
            context=context, context_mask=context_mask, proprio=proprio
        )
        result = [combined, mask]
        for expert_name in ("video", "action"):
            expert = getattr(engine, expert_name)
            condition = expert.text_embedding(combined)
            plan = expert.text_embedding.plan
            # Return the contiguous packed K/V allocation. Cloning only its
            # strided Value view would erase the measured 2*width row stride.
            packed = plan.values._base
            assert packed is not None and packed.numel() == 2 * plan.groups * plan.width
            result.extend((condition, plan.keys, packed.view(1, 2 * plan.groups, plan.width)))
            # The associative variant can prepare every current-state Value/O
            # contraction here. The plain variant has no such modules.
            for block in expert.blocks[:-1] if expert_name == "video" else expert.blocks:
                if hasattr(block.cross_attn, "update_state"):
                    block.cross_attn.update_state()
                    stats["contracted"] = True
        return tuple(result)

    condition_graph = GraphForward(prepare_condition, pool=original_graph.pool)

    def request_from_prepared(image, conditions, **kwargs):
        combined, mask, vc, vk, vv, ac, ak, av = conditions
        text_modules = (engine.video.text_embedding, engine.action.text_embedding)
        originals = [module.forward for module in text_modules]
        old_append = model._append_proprio_to_context
        old_encode, old_attention = engine.image_vae.original, engine._image_attention
        holders = [
            block.cross_attn
            for name in ("video", "action")
            for block in getattr(engine, name).blocks
            if hasattr(block.cross_attn, "update_state")
        ]
        old_prepared = [holder.state_prepared for holder in holders]
        try:
            model._append_proprio_to_context = lambda **kw: (combined, mask)
            for module, condition, keys, values in (
                (text_modules[0], vc, vk, vv),
                (text_modules[1], ac, ak, av),
            ):
                module.forward = lambda context, condition=condition: condition
                module.plan.keys, module.plan.values = keys, values[:, 1::2]
            for holder in holders:
                holder.state_prepared = True
            engine.image_vae.original = lambda videos, scale: videos
            engine._image_attention = False
            return original_request(image=image, **kwargs)
        finally:
            for module, forward in zip(text_modules, originals):
                module.forward = forward
            for holder, value in zip(holders, old_prepared):
                holder.state_prepared = value
            model._append_proprio_to_context = old_append
            engine.image_vae.original, engine._image_attention = old_encode, old_attention

    latent_graph = GraphForward(request_from_prepared, pool=original_graph.pool)

    class RequestGraph:
        forward = original_request

        @property
        def pool(self):
            return original_graph.pool

        @pool.setter
        def pool(self, value):
            original_graph.pool = latent_graph.pool = condition_graph.pool = value

        def clear(self):
            original_graph.clear()
            latent_graph.clear()
            condition_graph.clear()

        def __call__(self, **kwargs):
            pending = getattr(local, "pending", None)
            local.pending = None
            image = kwargs["image"]
            if pending is not None:
                pixels, version, latent, ready = pending
                if (
                    image.data_ptr() == pixels.data_ptr()
                    and image._version == version
                    and tuple(image.shape) == (1, 3, 384, 320)
                    and tuple(image.stride()[1:]) == tuple(pixels.stride()[-3:])
                ):
                    conditions = condition_graph(
                        **{key: kwargs[key] for key in ("proprio", "context", "context_mask")}
                    )
                    stats["condition_calls"] += 1
                    torch.cuda.current_stream().wait_event(ready)
                    latent.record_stream(torch.cuda.current_stream())
                    stats["consumed"] += 1
                    return latent_graph(
                        **{**kwargs, "image": latent.squeeze(2), "conditions": conditions}
                    )
                stats["unused"] += 1
                torch.cuda.current_stream().wait_event(ready)
            return original_graph(**kwargs)

    original_image = engine.gpu_image

    class EarlyImage:
        def __call__(self, *values, **kwargs):
            local.pending = None
            image = original_image(*values, **kwargs)
            sampler = getattr(model, "_oneflow_sampler", None)
            if (
                engine.installed
                and sampler is not None
                and sampler.history is not None
                and sampler.config.method == "oneflow"
                and sampler.config.steps >= 2
                and sampler.config.advance == 8
                and engine.mask_geometry is not None
                and image.is_cuda
                and image.dtype == torch.bfloat16
                and tuple(image.shape) in ((3, 384, 320), (1, 3, 384, 320))
            ):
                with engine.lock, torch.no_grad():
                    engine.guard.check()
                    pixels = image.unsqueeze(0) if image.ndim == 3 else image
                    vae_stream.wait_stream(torch.cuda.current_stream())
                    pixels.record_stream(vae_stream)
                    with torch.cuda.stream(vae_stream):
                        latent = encode_graph(pixels=pixels)
                        ready = torch.cuda.Event()
                        ready.record(vae_stream)
                    local.pending = pixels, pixels._version, latent, ready
                    stats["submitted"] += 1
            return image

        def close(self):
            vae_stream.synchronize()
            encode_graph.clear()
            encode_graph.forward = None
            original_image.close()

    original_infer, original_close = engine.infer_action, engine.close

    def infer_action(**kwargs):
        try:
            return original_infer(**kwargs)
        finally:
            pending = getattr(local, "pending", None)
            if pending is not None:
                stats["unused"] += 1
                torch.cuda.current_stream().wait_event(pending[3])
            local.pending = None

    def close():
        vae_stream.synchronize()
        latent_graph.clear()
        condition_graph.clear()
        latent_graph.forward = condition_graph.forward = None
        original_close()

    engine.gpu_image = EarlyImage()
    engine.request_graph = RequestGraph()
    engine.infer_action, engine.close = infer_action, close
    engine._condition_overlap_stats = stats
