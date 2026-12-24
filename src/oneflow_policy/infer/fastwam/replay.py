"""Installed-wheel Fast-WAM replay factory. All assets are explicit local inputs."""

import hashlib
import os
from pathlib import Path
import sys


def _load_fastwam_policy(checkpoint, dataset_stats, config, *, sigma_shift=5.0, sampling_seed=42):
    import torch
    from experiments.robotwin.fastwam_policy.deploy_policy import (
        WorldActionRobotWinPolicy,
        _compose_sim_cfg,
    )
    from oneflow_policy.backends.fastwam import attach_policy
    from oneflow_policy.config import backend_config

    cfg = _compose_sim_cfg(None, "sim_robotwin.yaml", "robotwin_uncond_3cam_384_1e-4")
    cfg.model.redirect_common_files = False
    cfg.model.skip_dit_load_from_pretrain = True
    cfg.model.action_dit_pretrained_path = None
    policy = WorldActionRobotWinPolicy(
        model_cfg=cfg.model,
        processor_cfg=cfg.data.train.processor,
        checkpoint_path=str(checkpoint),
        dataset_stats_path=Path(dataset_stats),
        device="cuda",
        model_dtype=getattr(torch, config["numerics"]["model_dtype"]),
        action_horizon=config["execution"]["active_horizon"],
        replan_steps=config["execution"]["execute_steps"],
        num_inference_steps=config["sampler"]["steps"],
        sigma_shift=sigma_shift,
        seed=sampling_seed,
        text_cfg_scale=1.0,
        negative_prompt="",
        rand_device="cpu",
        tiled=False,
        timing_enabled=False,
        num_video_frames=9,
    )
    policy.model.requires_grad_(False)
    attach_policy(policy.model, backend_config(config))
    return policy


def create_case(steps, options):
    from oneflow_policy.infer import FastWAMOptions, Infer
    from oneflow_policy.infer.benchmark import BenchmarkCase
    from oneflow_policy.infer.config import ENVIRONMENT_KEYS

    required = ("checkpoint", "dataset_stats", "native_root", "wan_assets", "observation")
    missing = [name for name in required if name not in options]
    if missing:
        raise ValueError(f"Missing Fast-WAM replay paths: {missing}")
    paths = {name: Path(options[name]).expanduser().resolve() for name in required}
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(path)
    import numpy as np

    with np.load(paths["observation"], allow_pickle=False) as data:
        cameras = {
            name: data[name].copy() for name in ("head_camera", "left_camera", "right_camera")
        }
        base_state = data["state"].copy()
        instruction = str(data["instruction"].item())
    observations = [
        dict(
            observation={
                name: dict(rgb=np.roll(cameras[name], i * 3, axis=1))
                for name in ("head_camera", "left_camera", "right_camera")
            },
            joint_action=dict(vector=base_state + np.float32(i * 0.0001)),
        )
        for i in range(8)
    ]
    config = dict(
        schema_version=1,
        backend="fastwam",
        method="oneflow",
        sampler=dict(
            steps=steps,
            source="gaussian",
            noise_coupling="shift",
            cold_start="native",
            update="affine",
        ),
        execution=dict(active_horizon=32, active_dim=14, execute_steps=8),
        numerics=dict(
            model_dtype="bfloat16",
            accumulation_dtype="float32",
            protocol=options.get("protocol", "robotwin50"),
        ),
    )
    original_cwd, original_path = Path.cwd(), list(sys.path)
    keys = (*ENVIRONMENT_KEYS, "DIFFSYNTH_SKIP_DOWNLOAD", "DIFFSYNTH_MODEL_BASE_PATH")
    previous = {key: os.environ.get(key) for key in keys}
    policy = owner = None

    def restore():
        os.chdir(original_cwd)
        sys.path[:] = original_path
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    try:
        sys.path.insert(0, str(paths["native_root"]))
        os.chdir(paths["native_root"])
        for key in ENVIRONMENT_KEYS:
            os.environ.pop(key, None)
        os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
        os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(paths["wan_assets"])
        policy = _load_fastwam_policy(
            paths["checkpoint"],
            paths["dataset_stats"],
            config,
            sigma_shift=options.get("sigma_shift", 5.0),
            sampling_seed=42,
        )
        owner = Infer(
            policy.model,
            "fastwam",
            accelerate=True,
            policy=policy,
            options=FastWAMOptions(
                plan=options.get("plan", "portable"), cutlass_include=options.get("cutlass_include")
            ),
        )
        step_index = 0

        def reset():
            nonlocal step_index
            step_index = 0
            owner.reset()

        def request():
            nonlocal step_index
            obs = observations[step_index % 8]
            step_index += 1
            return policy._infer_action_chunk(obs, instruction)

        def validate():
            import torch

            outputs = []
            for enabled in (False, True):
                owner.set_acceleration(enabled)
                reset()
                with torch.random.fork_rng(devices=[0]), torch.no_grad():
                    values = [np.asarray(request()).copy() for _ in range(8)]
                outputs.append(values)
            maximum = 0.0
            for expected, actual in zip(*outputs):
                if expected.shape != actual.shape or not np.isfinite(actual).all():
                    raise ValueError("Fast-WAM returned invalid actions during replay validation")
                np.testing.assert_allclose(actual, expected, atol=0.04, rtol=0.02)
                maximum = max(maximum, float(np.max(np.abs(actual - expected))))
            return dict(
                status="passed",
                scope="cold plus seven warm requests: eager OneFlow vs OneFlow+",
                action_max_abs=maximum,
                atol=0.04,
                rtol=0.02,
            )

        return BenchmarkCase(
            owner,
            request,
            reset,
            dict(
                boundary="CPU cameras/state to denormalized CPU actions",
                observation_sha256=hashlib.sha256(paths["observation"].read_bytes()).hexdigest(),
                checkpoint=str(paths["checkpoint"]),
                protocol=config["numerics"]["protocol"],
            ),
            restore,
            validate,
        )
    except BaseException:
        if owner is not None:
            owner.close()
        restore()
        raise
