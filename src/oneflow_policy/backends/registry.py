"""Capabilities and paper defaults for the five OneFlow model families."""

CAPABILITIES = {
    "mfp": {
        "oneflow_steps": (1, 4, 8, 10, 20),
        "native_steps": (1, 4, 5, 8, 10, 20),
        "updates": ("affine", "jacobi", "euler_prefix"),
        "source": ("zero", "gaussian"),
        "model_dtypes": ("float32", "float16", "bfloat16"),
        "accumulation_dtypes": ("float32",),
        "paper_defaults": {"steps": 8, "horizon": 16, "execute_steps": 4},
    },
    "xiaomi": {
        "oneflow_steps": (1, 4, 5, 8, 10, 20),
        "native_steps": (1, 4, 5, 10),
        "updates": ("affine", "jacobi", "euler_prefix"),
        "source": ("gaussian",),
        "model_dtypes": ("float32", "bfloat16"),
        "accumulation_dtypes": ("float32",),
        "paper_defaults": {"steps": 5, "horizon": 8, "execute_steps": 1},
    },
    "gr00t_n17": {
        "oneflow_steps": (1, 4, 8, 10, 20),
        "native_steps": (1, 4),
        "updates": ("affine", "jacobi", "euler_prefix"),
        "source": ("gaussian",),
        "model_dtypes": ("float32", "float16", "bfloat16"),
        "accumulation_dtypes": ("float32",),
        "paper_defaults": {"steps": 4, "horizon": 8, "execute_steps": 1},
    },
    "fastwam": {
        "oneflow_steps": (2, 4, 8, 10, 20),
        "native_steps": (1, 2, 4, 8, 10, 20),
        "updates": ("affine",),
        "source": ("gaussian",),
        "model_dtypes": ("float32", "bfloat16"),
        "accumulation_dtypes": ("float32", "bfloat16"),
        "paper_defaults": {"steps": 10, "horizon": 32, "execute_steps": 8},
    },
    "openwam": {
        "oneflow_steps": (2, 4, 8, 10, 20),
        "native_steps": (1, 2, 4, 8, 10, 20),
        "updates": ("affine", "jacobi", "euler_prefix"),
        "source": ("gaussian",),
        "model_dtypes": ("float32", "bfloat16"),
        "accumulation_dtypes": ("float32", "bfloat16"),
        "paper_defaults": {"steps": 10, "horizon": 32, "execute_steps": 8},
    },
}


def validate_mfp_fields(*, method, tail_noise, tail_state_init):
    """Shared field-value rules for FM/MFP declarative configs and backend constructors."""
    if tail_noise not in ("source", "gaussian"):
        raise ValueError("MFP tail_noise must be 'source' or 'gaussian'")
    if tail_state_init not in ("stage_residual", "endpoint_bridge"):
        raise ValueError("MFP tail_state_init must be 'stage_residual' or 'endpoint_bridge'")
    if method != "oneflow" and (tail_noise != "source" or tail_state_init != "stage_residual"):
        raise ValueError("MFP tail options require method='oneflow'")


def validate_xiaomi_fields(
    *,
    method,
    active_horizon,
    active_dim,
    advance,
    model_dtype,
    temporal_alignment,
    history_representation,
):
    """Shared field-value rules for Xiaomi declarative configs and BackendConfig."""
    if type(temporal_alignment) is not bool:
        raise ValueError("Xiaomi temporal_alignment must be boolean")
    if history_representation not in ("full", "endpoints"):
        raise ValueError("Xiaomi history_representation must be 'full' or 'endpoints'")
    if method != "oneflow" and (not temporal_alignment or history_representation != "full"):
        raise ValueError("Xiaomi history ablations require method='oneflow'")
    if active_dim != 7 or (active_horizon, advance) not in ((4, 4), (8, 1), (8, 2), (8, 4)):
        raise ValueError("Xiaomi requires D=7 and (H, E) in ((4,4), (8,1), (8,2), (8,4))")
    if model_dtype not in ("float32", "bfloat16"):
        raise ValueError("Xiaomi model_dtype must be 'float32' or 'bfloat16'")


def validate_fastwam_fields(
    *,
    method,
    noise_coupling,
    active_horizon,
    active_dim,
    advance,
    model_dtype,
    accumulation_dtype,
    protocol,
):
    """Shared field-value rules for Fast-WAM declarative configs and BackendConfig."""
    if protocol not in ("native_delta", "robotwin50"):
        raise ValueError("Unknown Fast-WAM numerical protocol")
    if protocol == "robotwin50" and (
        method != "oneflow" or model_dtype != "bfloat16" or accumulation_dtype != "float32"
    ):
        raise ValueError(
            "Fast-WAM robotwin50 protocol requires OneFlow, bfloat16 model, and float32 scan"
        )
    if accumulation_dtype not in ("float32", "bfloat16"):
        raise ValueError("Fast-WAM accumulation_dtype must be 'float32' or 'bfloat16'")
    if accumulation_dtype == "bfloat16" and model_dtype != "bfloat16":
        raise ValueError("BF16 accumulation requires a BF16 model")
    if (active_horizon, active_dim) != (32, 14) or advance not in (8, 16):
        raise ValueError("Fast-WAM RoboTwin configuration requires H=32, D=14, and E in (8, 16)")
    if model_dtype not in ("float32", "bfloat16"):
        raise ValueError("Fast-WAM model_dtype must be 'float32' or 'bfloat16'")
    if model_dtype == "bfloat16" and method == "native" and noise_coupling != "none":
        raise ValueError("BF16 Native Fast-WAM requires noise_coupling='none'")


def validate_openwam_fields(*, model_dtype, accumulation_dtype, visual_conditioning):
    """Shared field-value rules for OpenWAM declarative configs and BackendConfig."""
    if accumulation_dtype not in ("float32", "bfloat16"):
        raise ValueError("OpenWAM accumulation_dtype must be 'float32' or 'bfloat16'")
    if accumulation_dtype == "bfloat16" and model_dtype != "bfloat16":
        raise ValueError("BF16 accumulation requires a BF16 OpenWAM model")
    if visual_conditioning != "first_frame":
        raise ValueError(
            "OpenWAM OneFlow supports visual_conditioning='first_frame' (isolated mode)"
        )
