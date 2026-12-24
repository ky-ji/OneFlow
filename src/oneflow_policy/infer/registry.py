"""Lazy dispatch for five model families; no checkpoint loading."""

from importlib import import_module

from oneflow_policy.infer.config import normalize_backend, validate_mode
from oneflow_policy.infer.capabilities import validate_backend_mode, validate_options


def fastwam_deep_supported(config):
    return (config.method == "native" and config.steps == 1) or (
        config.method == "oneflow" and type(config.steps) is int and config.steps >= 2
    )


def resolve_mode(backend, model, mode, sampler=None):
    validate_mode(mode)
    if mode != "auto":
        return mode
    if backend in ("gr00t_n17", "xiaomi"):
        return "model_deep_tuned"
    if (
        backend == "mfp"
        and sampler is not None
        and type(getattr(model, "net", None)).__name__ == "MLP"
        and type(getattr(sampler, "encoder", None)).__name__ == "MLPEncoder"
        and (sampler.method, sampler.horizon, sampler.advance, sampler.tail_noise, sampler.steps)
        == ("oneflow", 16, 4, "gaussian", 8)
    ):
        # State uses the same owned FP16 execution / FP32 solver policy as
        # independent-camera RGB; the caller's checkpoint stays FP32.
        return "model_deep_fp16"
    if (
        backend == "mfp"
        and sampler is not None
        and type(getattr(model, "net", None)).__name__ == "MLP"
        and type(getattr(sampler, "encoder", None)).__name__ == "MultiImageObsEncoder"
        and (sampler.method, sampler.horizon, sampler.advance, sampler.tail_noise)
        == ("oneflow", 16, 4, "gaussian")
        and sampler.steps >= 2
    ):
        # Default RGB execution uses owned FP16 execution copies.
        # Shared-camera encoders do not support that path; retain FP32 there.
        return (
            "model_deep_tuned"
            if getattr(sampler.encoder, "share_rgb_model", False)
            else "model_deep_fp16"
        )
    if (
        backend == "openwam"
        and getattr(getattr(sampler, "config", None), "visual_conditioning", None) == "first_frame"
    ):
        import torch

        config = sampler.config
        if getattr(model, "dtype", None) in (torch.float32, torch.bfloat16) and (
            (config.method == "native" and config.steps == 1)
            or (config.method == "oneflow" and config.steps >= 2)
        ):
            return "model_deep_tuned"
        return "model_deep"
    if backend == "fastwam":
        import torch

        config = getattr(sampler or getattr(model, "_oneflow_sampler", None), "config", None)
        if (
            getattr(model, "torch_dtype", None) == torch.bfloat16
            and config is not None
            and fastwam_deep_supported(config)
            and (config.method != "native" or config.noise_coupling == "none")
        ):
            return "model_deep_tuned"
    return "model_fused"


def create_engine(backend, model, devices, *, mode="auto", sampler=None, options=None, policy=None):
    import torch

    backend = normalize_backend(backend)
    validate_options(backend, options, policy)
    validate_backend_mode(backend, mode)
    mode = resolve_mode(backend, model, mode, sampler)
    validate_backend_mode(backend, mode)
    if (
        backend == "fastwam"
        and options is not None
        and mode not in ("model_deep", "model_deep_tuned")
    ):
        raise ValueError("FastWAM options require a deep mode; they cannot be silently ignored")
    actual = next(model.parameters()).device
    if not devices or actual != torch.device(devices[0]):
        raise ValueError("The first accelerator device must contain the loaded native model")
    if backend in ("gr00t_n17", "xiaomi"):
        if (
            len(devices) != 1
            or sampler is None
            or mode not in ("cuda_graph", "model_fused", "model_deep", "model_deep_tuned")
        ):
            raise ValueError("N1.7/Xiaomi operators require one CUDA device and a sampler")
        if backend == "gr00t_n17":
            from oneflow_policy.infer.gr00t.owner import N17InferEngine

            return N17InferEngine(model, sampler, mode=mode, options=options, policy=policy)
        from oneflow_policy.infer.xiaomi.engine import create_xiaomi_engine

        return create_xiaomi_engine(model, sampler, mode=mode, options=options)
    if backend == "openwam":
        if (
            getattr(getattr(sampler, "config", None), "visual_conditioning", None) != "first_frame"
            or len(devices) != 1
            or mode not in ("cuda_graph", "model_fused", "model_deep", "model_deep_tuned")
        ):
            raise ValueError(
                "Isolated OpenWAM hardware execution requires first_frame conditioning and one CUDA device"
            )
        from oneflow_policy.infer.openwam.owner import OpenWAMEngine

        return OpenWAMEngine(model, sampler, mode=mode, options=options, policy=policy)
    if mode in ("model_deep", "model_deep_tuned", "model_deep_fp16", "model_deep_bf16"):
        if backend == "mfp" and len(devices) == 1 and sampler is not None:
            from oneflow_policy.infer.mfp.deep import MFPDeepEngine

            tuned = mode != "model_deep"
            precision = {"model_deep_fp16": "float16", "model_deep_bf16": "bfloat16"}.get(mode)
            return MFPDeepEngine(
                model,
                sampler,
                tune=tuned,
                capture_rng=tuned,
                batch_copy=tuned,
                host_packet=tuned,
                precision=precision,
                fuse_visual=precision == "float16",
            )
        if mode in ("model_deep_fp16", "model_deep_bf16"):
            raise ValueError("Reduced precision modes require FM/MFP RGB or State")
        if backend != "fastwam" or len(devices) != 1:
            raise ValueError("Deep modes require the single-GPU native FastWAM engine")
        config = getattr(sampler or getattr(model, "_oneflow_sampler", None), "config", None)
        if (
            config is None
            or not fastwam_deep_supported(config)
            or config.method == "native"
            and config.noise_coupling != "none"
        ):
            raise ValueError("Deep modes support native N=1 and OneFlow N>=2")
        from oneflow_policy.infer.fastwam.deep import FastWAMDeepEngine

        tuned = mode == "model_deep_tuned"
        engine = FastWAMDeepEngine(
            model,
            pipeline=True,
            ops=True,
            full_request=True,
            prefix_attention=True,
            tune_gemm=tuned,
            fast_guard=tuned,
            compact_prefix=tuned,
            image_preprocess=tuned,
            policy=policy,
        )
        try:
            from oneflow_policy.infer.fastwam.fixed import FastWAMOptions, install

            options = options or FastWAMOptions()
            if not isinstance(options, FastWAMOptions):
                raise TypeError("FastWAM options must be FastWAMOptions")
            if options.plan == "accepted" and not tuned:
                raise ValueError("Accepted plan requires model_deep_tuned")
            install(engine, options)
        except BaseException:
            engine.close()
            raise
        return engine
    module = import_module(f"oneflow_policy.infer.{backend}.engine")
    return getattr(module, backend + "_engine")(model, devices, mode=mode)
