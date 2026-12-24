"""Strict configuration validation for OneFlow models without importing PyTorch."""

from pathlib import Path

from oneflow_policy.backends.registry import (
    CAPABILITIES,
    validate_fastwam_fields,
    validate_mfp_fields,
    validate_openwam_fields,
    validate_xiaomi_fields,
)


def _strict(mapping, allowed, required, where):
    if not isinstance(mapping, dict):
        raise ValueError(f"{where} must be a mapping")
    extra, missing = set(mapping) - set(allowed), set(required) - set(mapping)
    if extra or missing:
        raise ValueError(f"{where}: unknown={sorted(extra)}, missing={sorted(missing)}")


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def validate_config(data):
    """Validate a declarative OneFlow or Native sampling configuration dictionary."""
    _strict(
        data,
        ("schema_version", "backend", "method", "sampler", "execution", "numerics"),
        ("schema_version", "backend", "method", "sampler", "execution", "numerics"),
        "config",
    )
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("Unsupported schema_version")
    backend, method = data["backend"], data["method"]
    if backend not in CAPABILITIES or method not in ("oneflow", "native"):
        raise ValueError("Unsupported backend or method")

    caps = CAPABILITIES[backend]
    sampler, execution, numerics = (data[k] for k in ("sampler", "execution", "numerics"))

    sampler_allowed = {"steps", "update", "source", "noise_coupling", "cold_start"}
    if backend == "mfp":
        sampler_allowed |= {"tail_noise", "tail_state_init"}
    elif backend == "xiaomi":
        sampler_allowed |= {"temporal_alignment", "history_representation"}
    _strict(
        sampler, sampler_allowed, ("steps", "source", "noise_coupling", "cold_start"), "sampler"
    )

    _strict(
        execution,
        ("active_horizon", "active_dim", "execute_steps"),
        ("active_horizon", "active_dim", "execute_steps"),
        "execution",
    )

    numerics_allowed = {"model_dtype", "accumulation_dtype"}
    if backend == "fastwam":
        numerics_allowed.add("protocol")
    elif backend == "openwam":
        numerics_allowed.add("visual_conditioning")
    _strict(numerics, numerics_allowed, ("model_dtype", "accumulation_dtype"), "numerics")

    steps = sampler["steps"]
    _positive(steps, "sampler.steps")
    allowed_steps = caps[f"{method}_steps"]
    if steps not in allowed_steps:
        raise ValueError(f"{backend}/{method} requires steps in {allowed_steps}")
    if sampler["source"] not in caps["source"]:
        raise ValueError(f"{backend} does not support source={sampler['source']!r}")
    if sampler["noise_coupling"] not in ("none", "shift"):
        raise ValueError("sampler.noise_coupling must be 'none' or 'shift'")
    if sampler["cold_start"] != "native":
        raise ValueError("sampler.cold_start must be 'native'")

    update = sampler.get("update")
    if method == "oneflow":
        if update not in caps["updates"]:
            raise ValueError(f"{backend}/oneflow requires sampler.update in {caps['updates']}")
        if sampler["noise_coupling"] != "shift":
            raise ValueError("OneFlow requires sampler.noise_coupling='shift'")
    elif update is not None:
        raise ValueError("Native method does not accept sampler.update")

    horizon = execution["active_horizon"]
    dim = execution["active_dim"]
    advance = execution["execute_steps"]
    _positive(horizon, "execution.active_horizon")
    _positive(dim, "execution.active_dim")
    _positive(advance, "execution.execute_steps")
    if advance > horizon:
        raise ValueError("execution.execute_steps cannot exceed execution.active_horizon")

    if numerics["model_dtype"] not in caps["model_dtypes"]:
        raise ValueError(f"{backend} requires numerics.model_dtype in {caps['model_dtypes']}")
    if numerics["accumulation_dtype"] not in caps["accumulation_dtypes"]:
        raise ValueError(
            f"{backend} requires numerics.accumulation_dtype in {caps['accumulation_dtypes']}"
        )
    if numerics["accumulation_dtype"] == "bfloat16" and numerics["model_dtype"] != "bfloat16":
        raise ValueError("BF16 accumulation requires numerics.model_dtype='bfloat16'")
    if backend == "mfp":
        validate_mfp_fields(
            method=method,
            tail_noise=sampler.get("tail_noise", "gaussian" if method == "oneflow" else "source"),
            tail_state_init=sampler.get("tail_state_init", "stage_residual"),
        )
    elif backend == "fastwam":
        validate_fastwam_fields(
            method=method,
            noise_coupling=sampler["noise_coupling"],
            active_horizon=horizon,
            active_dim=dim,
            advance=advance,
            model_dtype=numerics["model_dtype"],
            accumulation_dtype=numerics["accumulation_dtype"],
            protocol=numerics.get("protocol", "native_delta"),
        )
    elif backend == "openwam":
        validate_openwam_fields(
            model_dtype=numerics["model_dtype"],
            accumulation_dtype=numerics["accumulation_dtype"],
            visual_conditioning=numerics.get("visual_conditioning", "first_frame"),
        )
    elif backend == "xiaomi":
        validate_xiaomi_fields(
            method=method,
            active_horizon=horizon,
            active_dim=dim,
            advance=advance,
            model_dtype=numerics["model_dtype"],
            temporal_alignment=sampler.get("temporal_alignment", True),
            history_representation=sampler.get("history_representation", "full"),
        )
    elif backend == "gr00t_n17":
        if method == "native" and sampler["noise_coupling"] != "none":
            raise ValueError("GR00T N1.7 native mode requires sampler.noise_coupling='none'")
    return data


def load_config(path):
    """Load and validate a YAML or JSON OneFlow configuration file."""
    import json

    file = Path(path)
    text = file.read_text(encoding="utf-8")
    if file.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        import yaml

        data = yaml.safe_load(text)
    return validate_config(data)


def backend_config(config):
    """Convert a validated config dictionary into its backend-specific dataclass."""
    config = validate_config(config)
    backend, method = config["backend"], config["method"]
    s, e, n = config["sampler"], config["execution"], config["numerics"]
    if backend == "mfp":
        from oneflow_policy.backends.mfp import MFPConfig

        return MFPConfig(
            steps=s["steps"],
            horizon=e["active_horizon"],
            advance=e["execute_steps"],
            method=method,
            update=s.get("update"),
            noise_coupling=s["noise_coupling"],
            tail_noise=s.get("tail_noise", "gaussian" if method == "oneflow" else "source"),
            tail_state_init=s.get("tail_state_init", "stage_residual"),
        )
    if backend == "fastwam":
        from oneflow_policy.backends.fastwam import BackendConfig

        return BackendConfig(
            steps=s["steps"],
            method=method,
            update=s.get("update"),
            noise_coupling=s["noise_coupling"],
            route=method,
            advance=e["execute_steps"],
            active_horizon=e["active_horizon"],
            active_dim=e["active_dim"],
            expected_model_dtype=n["model_dtype"],
            accumulation_dtype=n["accumulation_dtype"],
            protocol=n.get("protocol", "native_delta"),
        )
    if backend == "xiaomi":
        from oneflow_policy.backends.xiaomi import BackendConfig

        return BackendConfig(
            steps=s["steps"],
            method=method,
            update=s.get("update"),
            noise_coupling=s["noise_coupling"],
            route=method,
            advance=e["execute_steps"],
            active_horizon=e["active_horizon"],
            active_dim=e["active_dim"],
            expected_model_dtype=n["model_dtype"],
            temporal_alignment=s.get("temporal_alignment", True),
            history_representation=s.get("history_representation", "full"),
        )
    if backend == "gr00t_n17":
        if method == "native":
            raise ValueError(
                "GR00T N1.7 native mode has no sampler config; call attach_policy(policy, method='native', config=N17Config(steps=...))"
            )
        from oneflow_policy.backends.gr00t_n17 import N17Config

        return N17Config(
            steps=s["steps"],
            active_horizon=e["active_horizon"],
            execute_steps=e["execute_steps"],
            update=s["update"],
        )
    if backend == "openwam":
        from oneflow_policy.backends.openwam import BackendConfig

        return BackendConfig(
            steps=s["steps"],
            advance=e["execute_steps"],
            active_horizon=e["active_horizon"],
            active_dim=e["active_dim"],
            method=method,
            update=s.get("update"),
            noise_coupling=s["noise_coupling"],
            route="sequential" if method == "native" and s["noise_coupling"] == "none" else method,
            expected_model_dtype=n["model_dtype"],
            visual_conditioning=n.get("visual_conditioning", "first_frame"),
            accumulation_dtype=n["accumulation_dtype"],
        )
    raise ValueError(f"Unsupported backend {backend!r}")
