"""Explicit local checkpoint/NPZ replay through the public Xiaomi Infer owner."""


def create_case(steps, options):
    from pathlib import Path
    import hashlib
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
    from oneflow_policy.backends.xiaomi import BackendConfig
    from oneflow_policy.backends.xiaomi_model import (
        ModelAdapter,
        configure_processor_horizon,
        verify_checkpoint,
        verify_loaded_sources,
    )
    from oneflow_policy.infer import Infer, XiaomiOptions
    from oneflow_policy.infer.benchmark import BenchmarkCase
    from oneflow_policy.infer.replay import validate_requests

    checkpoint, observation = (
        Path(options[key]).expanduser().resolve() for key in ("checkpoint", "observation")
    )
    record = verify_checkpoint(checkpoint, options.get("suite", "fractal"))
    robot = record["robot_type"]
    with np.load(observation, allow_pickle=False) as data:
        image, state = data["image"].copy(), data["state"].copy()
        instruction = str(data["instruction"].item())
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Xiaomi replay image must be HWC uint8 RGB")
    if state.shape != (32,) or not np.isfinite(state).all():
        raise ValueError("Xiaomi replay state must be 32 prepared coordinates")
    model = (
        AutoModel.from_pretrained(
            checkpoint,
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation={"": "eager", "vlm_config": "sdpa", "dit_config": "eager"},
            dtype=torch.bfloat16,
        )
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    processor = AutoProcessor.from_pretrained(
        checkpoint,
        trust_remote_code=True,
        local_files_only=True,
        use_fast=False,
    )
    verify_loaded_sources(model, processor, record)
    horizon = options.get("horizon", 8)
    configure_processor_horizon(processor, robot, horizon)
    sampler = ModelAdapter(
        model,
        BackendConfig(
            steps=steps,
            advance=options.get("execute_steps", 1),
            active_horizon=horizon,
        ),
    ).sampler
    native_processor = processor
    if options.get("processor_metadata", False) or options.get("gpu_pixels", False):
        from oneflow_policy.infer.xiaomi.processor import PreparedProcessor

        processor = PreparedProcessor(
            native_processor, gpu_pixels=options.get("gpu_pixels", False), device=model.device
        )
    prompt = (
        "<|im_start|>user\nThe following observations are captured from multiple views.\n"
        "# Ego View\n<|vision_start|><|image_pad|><|vision_end|>\n"
        f"Generate robot actions for the task:\n{instruction} /no_cot<|im_end|>\n"
        "<|im_start|>assistant\n<cot></cot><|im_end|>\n"
    )
    images = [Image.fromarray(np.roll(image, i * 3, axis=1)) for i in range(8)]
    index = 0

    def reset():
        nonlocal index
        index = 0
        owner.reset()

    @torch.inference_mode()
    def request():
        nonlocal index
        # The baseline uses the original processor as well as the original model.
        active_processor = processor if owner.accelerated else native_processor
        prepared = active_processor(
            text=[prompt],
            images=[images[index % 8]],
            videos=None,
            padding=True,
            return_tensors="pt",
        )
        metadata = getattr(prepared, "_oneflow_metadata", None)
        inputs = prepared.to(model.device)
        if metadata is not None:
            inputs["_oneflow_metadata"] = metadata
        inputs.update(
            state=torch.from_numpy(state + (index % 8) * np.float32(0.0001)).to(
                model.device, model.dtype
            )[None, None],
            action_mask=active_processor.get_action_mask(robot).to(model.device, model.dtype),
            seed=9100 + index,
        )
        actions = owner(**inputs).actions
        index += 1
        return active_processor.decode_action(actions, robot).float().cpu().numpy()

    mode = options.get("mode", "model_deep_tuned")
    default_attention = "cudnn" if mode in ("auto", "model_deep_tuned") else "default"
    owner = Infer(
        model,
        "xiaomi",
        sampler=sampler,
        accelerate=True,
        mode=mode,
        options=XiaomiOptions(
            packed=options.get("packed", True),
            attention=options.get("attention", default_attention),
        ),
    )

    return BenchmarkCase(
        owner,
        request,
        reset,
        dict(
            boundary="CPU PIL image/prepared state to decoded CPU actions",
            checkpoint=str(checkpoint),
            checkpoint_revision=record["revision"],
            observation_sha256=hashlib.sha256(observation.read_bytes()).hexdigest(),
            changing_inputs=8,
            processor_metadata=options.get("processor_metadata", False),
            gpu_pixels=options.get("gpu_pixels", False),
        ),
        validate=lambda: validate_requests(owner, request, reset, atol=0.05, rtol=0.02),
    )
