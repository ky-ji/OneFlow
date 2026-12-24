"""Public execution contracts, importable without Torch or native model packages."""

from importlib import import_module

from oneflow_policy.infer.config import normalize_backend, validate_mode

_BASIC = ("eager", "cuda_graph", "model_fused")
_DEEP = ("cuda_graph", "model_fused", "model_deep", "model_deep_tuned")
_CONTRACTS = {
    "mfp": (
        "FM / MFP",
        (*_BASIC, "model_deep", "model_deep_tuned", "model_deep_fp16", "model_deep_bf16"),
        "RGB deep modes require MLP, MultiImageObsEncoder, H16/E4 and Gaussian tail.",
    ),
    "gr00t_n17": (
        "GR00T N1.7",
        _DEEP,
        "N1.7 OneFlow sampler attached to the same action head; CUDA eval.",
    ),
    "xiaomi": (
        "Xiaomi Robotics 0",
        _DEEP,
        "OneFlow only; BF16 CUDA eval, batch one, SDPA backbone.",
    ),
    "fastwam": (
        "Fast-WAM",
        (*_BASIC, "model_deep", "model_deep_tuned"),
        "Deep modes: native N1 or OneFlow N>=2. Accepted plan requires its recorded runtime.",
    ),
    "openwam": (
        "OpenWAM",
        _DEEP,
        "Requires isolated first_frame conditioning; single CUDA device.",
    ),
}
_OPTION_TYPES = {
    "fastwam": ("fastwam.fixed", "FastWAMOptions"),
    "openwam": ("openwam.options", "OpenWAMOptions"),
    "gr00t_n17": ("gr00t.n17_options", "N17Options"),
    "xiaomi": ("xiaomi.engine", "XiaomiOptions"),
}


def capabilities(backend=None):
    """Return supported API contracts, not a claim of checkpoint/performance validation."""
    if backend is None:
        return {name: capabilities(name) for name in _CONTRACTS}
    backend = normalize_backend(backend)
    family, modes, constraints = _CONTRACTS[backend]
    return dict(
        backend=backend,
        family=family,
        modes=["auto", *modes],
        cpu_modes=["eager"] if "eager" in modes else [],
        constraints=constraints,
        options=_OPTION_TYPES.get(backend, (None, None))[1],
    )


def validate_backend_mode(backend, mode):
    backend, mode = normalize_backend(backend), validate_mode(mode)
    if mode != "auto" and mode not in _CONTRACTS[backend][1]:
        raise ValueError(f"{backend} does not support mode {mode!r}; see infer.capabilities()")
    return mode


def validate_options(backend, options, policy=None):
    backend = normalize_backend(backend)
    if policy is not None and backend not in ("gr00t_n17", "openwam", "fastwam"):
        raise ValueError("policy= is supported only by gr00t_n17, openwam, and fastwam")
    if options is None:
        return
    if backend not in _OPTION_TYPES:
        raise ValueError(f"{backend} has no backend options; use mode=...")
    module, name = _OPTION_TYPES[backend]
    expected = getattr(import_module("oneflow_policy.infer." + module), name)
    if not isinstance(options, expected):
        raise TypeError(f"{backend} options must be {name}")
