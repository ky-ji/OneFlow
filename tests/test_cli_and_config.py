"""Tests for OneFlow configuration validation, lazy imports, and CLI commands."""

import json
import subprocess
import sys

import pytest

from oneflow_policy import __version__, package_info
from oneflow_policy.backends.registry import CAPABILITIES
from oneflow_policy.cli import main as cli_main
from oneflow_policy.config import backend_config, load_config, validate_config


def test_package_import_is_lightweight():
    code = (
        "import sys, oneflow_policy; "
        "assert not any(m.startswith('oneflow_policy.backends.') or m.startswith('oneflow_policy.infer.') "
        "for m in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    info = package_info()
    assert info["name"] == "oneflow-policy"
    assert info["package"] == "oneflow_policy"
    assert info["version"] == __version__


@pytest.mark.parametrize(
    ("backend", "steps", "horizon", "dim", "advance", "dtype"),
    [
        ("mfp", 8, 16, 7, 4, "float32"),
        ("xiaomi", 5, 8, 7, 1, "bfloat16"),
        ("gr00t_n17", 4, 8, 7, 1, "bfloat16"),
        ("fastwam", 10, 32, 14, 8, "bfloat16"),
        ("openwam", 10, 32, 20, 8, "bfloat16"),
    ],
)
def test_validate_and_convert_paper_configs(tmp_path, backend, steps, horizon, dim, advance, dtype):
    raw = {
        "schema_version": 1,
        "backend": backend,
        "method": "oneflow",
        "sampler": {
            "steps": steps,
            "update": "affine",
            "source": "zero" if backend == "mfp" else "gaussian",
            "noise_coupling": "shift",
            "cold_start": "native",
        },
        "execution": {
            "active_horizon": horizon,
            "active_dim": dim,
            "execute_steps": advance,
        },
        "numerics": {
            "model_dtype": dtype,
            "accumulation_dtype": "float32",
        },
    }
    validated = validate_config(raw)
    assert validated["backend"] == backend

    cfg_path = tmp_path / f"{backend}.json"
    cfg_path.write_text(json.dumps(raw))
    assert load_config(cfg_path) == validated

    dc = backend_config(validated)
    assert dc.steps == steps
    if backend == "mfp":
        assert dc.horizon == horizon and dc.advance == advance and dc.update == "affine"
    elif backend == "gr00t_n17":
        assert (
            dc.active_horizon == horizon and dc.execute_steps == advance and dc.update == "affine"
        )
    else:
        assert dc.active_horizon == horizon and dc.advance == advance and dc.update == "affine"


def test_validate_config_rejects_invalid_combinations():
    bad = {
        "schema_version": 1,
        "backend": "gr00t_n17",
        "method": "native",
        "sampler": {
            "steps": 4,
            "update": "affine",
            "source": "gaussian",
            "noise_coupling": "none",
            "cold_start": "native",
        },
        "execution": {"active_horizon": 8, "active_dim": 7, "execute_steps": 1},
        "numerics": {"model_dtype": "bfloat16", "accumulation_dtype": "float32"},
    }
    with pytest.raises(ValueError, match="Native method"):
        validate_config(bad)

    bad["backend"] = "unknown_model"
    with pytest.raises(ValueError, match="Unsupported backend"):
        validate_config(bad)

    # Backend-specific capability constraints must be rejected during validation.
    fastwam_bad_update = {
        "schema_version": 1,
        "backend": "fastwam",
        "method": "oneflow",
        "sampler": {
            "steps": 10,
            "update": "jacobi",
            "source": "gaussian",
            "noise_coupling": "shift",
            "cold_start": "native",
        },
        "execution": {"active_horizon": 32, "active_dim": 14, "execute_steps": 8},
        "numerics": {"model_dtype": "bfloat16", "accumulation_dtype": "float32"},
    }
    with pytest.raises(ValueError, match="update"):
        validate_config(fastwam_bad_update)

    fastwam_bad_dtype = {
        **fastwam_bad_update,
        "sampler": {**fastwam_bad_update["sampler"], "update": "affine"},
        "numerics": {"model_dtype": "bfloat16", "accumulation_dtype": "float64"},
    }
    with pytest.raises(ValueError, match="accumulation_dtype"):
        validate_config(fastwam_bad_dtype)

    fastwam_bad_model_dtype = {
        **fastwam_bad_update,
        "sampler": {**fastwam_bad_update["sampler"], "update": "affine"},
        "numerics": {"model_dtype": "float16", "accumulation_dtype": "float32"},
    }
    with pytest.raises(ValueError, match="model_dtype"):
        validate_config(fastwam_bad_model_dtype)

    # MFP Native config converts cleanly and constructs StreamingSampler without error.
    from oneflow_policy.backends.mfp import StreamingSampler

    mfp_native = backend_config(
        {
            "schema_version": 1,
            "backend": "mfp",
            "method": "native",
            "sampler": {
                "steps": 5,
                "source": "zero",
                "noise_coupling": "none",
                "cold_start": "native",
            },
            "execution": {"active_horizon": 16, "active_dim": 7, "execute_steps": 4},
            "numerics": {"model_dtype": "float32", "accumulation_dtype": "float32"},
        }
    )
    mfp_sampler = StreamingSampler(
        None,
        None,
        steps=mfp_native.steps,
        horizon=mfp_native.horizon,
        advance=mfp_native.advance,
        method=mfp_native.method,
        update=mfp_native.update,
        noise_coupling=mfp_native.noise_coupling,
        tail_noise=mfp_native.tail_noise,
        tail_state_init=mfp_native.tail_state_init,
    )
    assert mfp_sampler.steps == 5 and mfp_sampler.method == "native"


def test_cli_info_capabilities_validate_and_benchmark_dry_run(tmp_path, capsys):
    assert cli_main(["info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["name"] == "oneflow-policy"
    assert info["package"] == "oneflow_policy"
    assert set(info["backends"]) == set(CAPABILITIES)

    assert cli_main(["capabilities", "--backend", "gr00t_n17"]) == 0
    cap = json.loads(capsys.readouterr().out)
    assert cap["backend"] == "gr00t_n17"
    assert "model_deep_tuned" in cap["modes"]

    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "backend": "fastwam",
                "method": "oneflow",
                "sampler": {
                    "steps": 10,
                    "update": "affine",
                    "source": "gaussian",
                    "noise_coupling": "shift",
                    "cold_start": "native",
                },
                "execution": {"active_horizon": 32, "active_dim": 14, "execute_steps": 8},
                "numerics": {"model_dtype": "bfloat16", "accumulation_dtype": "float32"},
            }
        )
    )
    assert cli_main(["validate-config", "--config", str(cfg_file)]) == 0
    loaded = json.loads(capsys.readouterr().out)
    assert loaded["sampler"]["steps"] == 10

    # Benchmark subcommand must accept `--factory` directly without requiring `--`.
    options_file = tmp_path / "bench-options.json"
    options_file.write_text("{}")
    out_file = tmp_path / "bench-out.json"
    assert (
        cli_main(
            [
                "benchmark",
                "--factory",
                "math:ceil",
                "--options",
                str(options_file),
                "--output",
                str(out_file),
                "--dry-run",
            ]
        )
        == 0
    )
    dry_run = json.loads(capsys.readouterr().out)
    assert dry_run["factory"] == "math:ceil"


@pytest.mark.parametrize(
    "bad_cfg",
    [
        # Xiaomi invalid ablation fields and native+ablation mismatches
        {
            "schema_version": 1,
            "backend": "xiaomi",
            "method": "oneflow",
            "sampler": {
                "steps": 5,
                "update": "affine",
                "source": "gaussian",
                "noise_coupling": "shift",
                "cold_start": "native",
                "history_representation": "typo",
            },
            "execution": {"active_horizon": 8, "active_dim": 7, "execute_steps": 1},
            "numerics": {"model_dtype": "bfloat16", "accumulation_dtype": "float32"},
        },
        {
            "schema_version": 1,
            "backend": "xiaomi",
            "method": "oneflow",
            "sampler": {
                "steps": 5,
                "update": "affine",
                "source": "gaussian",
                "noise_coupling": "shift",
                "cold_start": "native",
                "temporal_alignment": "yes",
            },
            "execution": {"active_horizon": 8, "active_dim": 7, "execute_steps": 1},
            "numerics": {"model_dtype": "bfloat16", "accumulation_dtype": "float32"},
        },
        {
            "schema_version": 1,
            "backend": "xiaomi",
            "method": "native",
            "sampler": {
                "steps": 5,
                "source": "gaussian",
                "noise_coupling": "none",
                "cold_start": "native",
                "history_representation": "endpoints",
            },
            "execution": {"active_horizon": 8, "active_dim": 7, "execute_steps": 1},
            "numerics": {"model_dtype": "bfloat16", "accumulation_dtype": "float32"},
        },
        {
            "schema_version": 1,
            "backend": "xiaomi",
            "method": "native",
            "sampler": {
                "steps": 5,
                "source": "gaussian",
                "noise_coupling": "none",
                "cold_start": "native",
                "temporal_alignment": False,
            },
            "execution": {"active_horizon": 8, "active_dim": 7, "execute_steps": 1},
            "numerics": {"model_dtype": "bfloat16", "accumulation_dtype": "float32"},
        },
        # MFP invalid tail options and native+tail option mismatches
        {
            "schema_version": 1,
            "backend": "mfp",
            "method": "oneflow",
            "sampler": {
                "steps": 8,
                "update": "affine",
                "source": "zero",
                "noise_coupling": "shift",
                "cold_start": "native",
                "tail_noise": "typo",
            },
            "execution": {"active_horizon": 16, "active_dim": 7, "execute_steps": 4},
            "numerics": {"model_dtype": "float32", "accumulation_dtype": "float32"},
        },
        {
            "schema_version": 1,
            "backend": "mfp",
            "method": "oneflow",
            "sampler": {
                "steps": 8,
                "update": "affine",
                "source": "zero",
                "noise_coupling": "shift",
                "cold_start": "native",
                "tail_state_init": "typo",
            },
            "execution": {"active_horizon": 16, "active_dim": 7, "execute_steps": 4},
            "numerics": {"model_dtype": "float32", "accumulation_dtype": "float32"},
        },
        {
            "schema_version": 1,
            "backend": "mfp",
            "method": "native",
            "sampler": {
                "steps": 5,
                "source": "zero",
                "noise_coupling": "none",
                "cold_start": "native",
                "tail_noise": "gaussian",
            },
            "execution": {"active_horizon": 16, "active_dim": 7, "execute_steps": 4},
            "numerics": {"model_dtype": "float32", "accumulation_dtype": "float32"},
        },
        # Fast-WAM BF16 native with shift coupling
        {
            "schema_version": 1,
            "backend": "fastwam",
            "method": "native",
            "sampler": {
                "steps": 10,
                "source": "gaussian",
                "noise_coupling": "shift",
                "cold_start": "native",
            },
            "execution": {"active_horizon": 32, "active_dim": 14, "execute_steps": 8},
            "numerics": {"model_dtype": "bfloat16", "accumulation_dtype": "float32"},
        },
        # GR00T N1.7 native with shift coupling
        {
            "schema_version": 1,
            "backend": "gr00t_n17",
            "method": "native",
            "sampler": {
                "steps": 4,
                "source": "gaussian",
                "noise_coupling": "shift",
                "cold_start": "native",
            },
            "execution": {"active_horizon": 8, "active_dim": 7, "execute_steps": 1},
            "numerics": {"model_dtype": "bfloat16", "accumulation_dtype": "float32"},
        },
    ],
)
def test_validate_config_and_cli_reject_backend_invalid_values(tmp_path, bad_cfg):
    with pytest.raises(ValueError):
        validate_config(bad_cfg)
    cfg_file = tmp_path / "bad.json"
    cfg_file.write_text(json.dumps(bad_cfg))
    with pytest.raises(SystemExit) as exc:
        cli_main(["validate-config", "--config", str(cfg_file)])
    assert exc.value.code == 2


def test_validate_config_and_cli_accept_valid_backend_ablations(tmp_path, capsys):
    for cfg in (
        {
            "schema_version": 1,
            "backend": "xiaomi",
            "method": "oneflow",
            "sampler": {
                "steps": 5,
                "update": "affine",
                "source": "gaussian",
                "noise_coupling": "shift",
                "cold_start": "native",
                "temporal_alignment": False,
                "history_representation": "endpoints",
            },
            "execution": {"active_horizon": 8, "active_dim": 7, "execute_steps": 1},
            "numerics": {"model_dtype": "bfloat16", "accumulation_dtype": "float32"},
        },
        {
            "schema_version": 1,
            "backend": "mfp",
            "method": "oneflow",
            "sampler": {
                "steps": 8,
                "update": "affine",
                "source": "zero",
                "noise_coupling": "shift",
                "cold_start": "native",
                "tail_noise": "source",
                "tail_state_init": "endpoint_bridge",
            },
            "execution": {"active_horizon": 16, "active_dim": 7, "execute_steps": 4},
            "numerics": {"model_dtype": "float32", "accumulation_dtype": "float32"},
        },
    ):
        cfg_file = tmp_path / f"{cfg['backend']}_ablation.json"
        cfg_file.write_text(json.dumps(cfg))
        assert cli_main(["validate-config", "--config", str(cfg_file)]) == 0
        parsed = json.loads(capsys.readouterr().out)
        dc = backend_config(parsed)
        assert dc.steps == cfg["sampler"]["steps"]
