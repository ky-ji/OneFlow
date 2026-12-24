"""Inference switches shared by Python, environment and runtime YAML."""

import os

MODES = (
    "auto",
    "eager",
    "cuda_graph",
    "model_fused",
    "model_deep",
    "model_deep_tuned",
    "model_deep_fp16",
    "model_deep_bf16",
)
ENVIRONMENT_KEYS = (
    "ONEFLOW_INFER_ENABLED",
    "ONEFLOW_INFER_MODE",
    "ONEFLOW_ACCELERATOR_DEVICES",
    "ONEFLOW_ACCELERATOR_MODE",
)


def validate_mode(mode):
    if mode not in MODES:
        raise ValueError(f"Unknown Infer mode {mode!r}; expected one of {MODES}")
    return mode


def normalize_backend(backend):
    if backend in ("dp", "fm"):
        backend = "mfp"
    if backend not in ("mfp", "gr00t_n17", "xiaomi", "fastwam", "openwam"):
        raise ValueError(f"Unknown Infer backend {backend!r}")
    return backend


def environment_switch():
    """Return None when unconfigured. An explicit off disables acceleration."""
    enabled = os.environ.get("ONEFLOW_INFER_ENABLED")
    if enabled is not None:
        if enabled not in ("0", "1"):
            raise ValueError("ONEFLOW_INFER_ENABLED must be 0 or 1")
        if enabled == "0":
            return False, "auto", None
        return True, validate_mode(os.environ.get("ONEFLOW_INFER_MODE", "auto")), None
    value = os.environ.get("ONEFLOW_ACCELERATOR_DEVICES")
    if value is None:
        return None
    names = value.split(",")
    if any(not name.strip().isdigit() for name in names):
        raise ValueError("ONEFLOW_ACCELERATOR_DEVICES needs comma-separated local GPU indices")
    devices = [f"cuda:{int(name)}" for name in names]
    return True, validate_mode(os.environ.get("ONEFLOW_ACCELERATOR_MODE", "cuda_graph")), devices
