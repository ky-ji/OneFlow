"""OpenWAM first-frame replay with explicit checkpoint and data-only NPZ inputs."""


def create_case(steps, options):
    from pathlib import Path
    import hashlib
    import numpy as np
    import torch
    from PIL import Image
    from openwam.deploy.model_loader import load_from_checkpoint_dir
    from openwam.deploy.obs_preprocess import ObsPreprocessor
    from openwam.deploy.denoise_schedule import make_schedule
    from oneflow_policy.backends.openwam import BackendConfig, attach_policy
    from oneflow_policy.infer import Infer, OpenWAMOptions
    from oneflow_policy.infer.benchmark import BenchmarkCase
    from oneflow_policy.infer.replay import validate_requests

    checkpoint, observation = (
        Path(options[key]).expanduser().resolve() for key in ("checkpoint", "observation")
    )
    with np.load(observation, allow_pickle=False) as data:
        cameras = {key: data[key].copy() for key in ("head_camera", "left_camera", "right_camera")}
        state, instruction = data["state"].copy(), str(data["instruction"].item())
    if state.shape != (20,) or not np.isfinite(state).all():
        raise ValueError("OpenWAM RoboTwin replay requires 20 eef state coordinates")
    cfg, model = load_from_checkpoint_dir(
        str(checkpoint),
        device="cuda:0",
        ckpt_name=options.get("checkpoint_name", "checkpoint_step_9890.safetensors"),
    )
    model.eval().requires_grad_(False)
    model.build_mot_driver()
    sampler = attach_policy(
        model,
        BackendConfig(
            steps=steps,
            advance=8,
            active_horizon=32,
            active_dim=20,
            method="oneflow",
            update="affine",
            noise_coupling="shift",
            expected_model_dtype=str(model.dtype).removeprefix("torch."),
            visual_conditioning="first_frame",
        ),
    )
    schedule = make_schedule(
        "sync",
        model.video_scheduler,
        model.action_scheduler,
        num_steps=steps,
        shift=model.action_backbone.shift_action,
        shift_video=model.video_backbone.shift_video,
    )
    processor, prompt_cache = ObsPreprocessor.from_cfg(cfg), {}
    owner = Infer(
        model,
        "openwam",
        sampler=sampler,
        accelerate=True,
        mode=options.get("mode", "auto"),
        options=OpenWAMOptions(**options.get("operators", {})),
        policy=processor,
    )
    index = 0

    def reset():
        nonlocal index
        index = 0
        owner.reset()

    @torch.inference_mode()
    def request():
        nonlocal index
        prepared = processor.preprocess(
            dict(
                images={
                    dst: Image.fromarray(np.roll(cameras[src], (index % 8) * 3, axis=1))
                    for dst, src in (
                        ("head_camera", "head_camera"),
                        ("left_wrist_camera", "left_camera"),
                        ("right_wrist_camera", "right_camera"),
                    )
                },
                state=state + (index % 8) * np.float32(0.0001),
                prompt="A video recorded from a robot's point of view executing the following instruction: "
                + instruction,
            )
        )
        index += 1
        return model.generate(
            schedule,
            prompt=prepared["prompt"],
            first_frame_image=[prepared["image"]],
            num_frames=9,
            action_num_frames=33,
            height=384,
            width=320,
            seed=42,
            tiled=False,
            decode_video=False,
            cfg_scale=1.0,
            prompt_embed_cache=prompt_cache,
            proprio=model.normalize_deploy_proprio(prepared["state"]),
        )["actions"]

    return BenchmarkCase(
        owner,
        request,
        reset,
        dict(
            boundary="CPU cameras/eef state to decoded CPU actions",
            checkpoint=str(checkpoint),
            visual_conditioning="first_frame",
            observation_sha256=hashlib.sha256(observation.read_bytes()).hexdigest(),
            changing_inputs=8,
        ),
        validate=lambda: validate_requests(owner, request, reset, atol=0.04, rtol=0.02),
    )
