"""Public release contracts across the five model families, without native assets."""

import json
from types import SimpleNamespace

import pytest
import torch

from oneflow_policy.infer import Infer, capabilities
from oneflow_policy.infer.benchmark import BenchmarkCase, sweep
from oneflow_policy.infer.capabilities import validate_backend_mode


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.dtype = torch.bfloat16

    def infer_action(self, **request):
        return request

    def get_action(self, *args, **kwargs):
        return args, kwargs


@pytest.mark.parametrize("backend", ["mfp", "gr00t_n17", "xiaomi", "fastwam", "openwam"])
def test_public_owner_is_transactional_and_preserves_sampler_on_failed_install(
    monkeypatch, backend
):
    import oneflow_policy.infer.engine as public

    model = Model().eval()
    sampler = SimpleNamespace(
        engine=None,
        history=object(),
        config=SimpleNamespace(expected_model_dtype="bfloat16"),
        sample=lambda *args, **kwargs: (args, kwargs),
        reset=lambda: None,
    )
    model._oneflow_sampler = sampler
    model.action_head = SimpleNamespace(_oneflow_n17_sampler=sampler)
    original_history = sampler.history
    restored = []

    # The lifecycle is device-independent; actual GPU operators have a separate gate.
    def create(*args, **kwargs):
        def install():
            model.infer_action = lambda **kw: "temporary hook"
            raise RuntimeError("failed installation")

        def close():
            del model.infer_action
            restored.append(True)

        return SimpleNamespace(install=install, close=close)

    monkeypatch.setattr(public, "create_engine", create)
    with Infer(model, backend, sampler=sampler, mode="eager") as owner:
        with pytest.raises(RuntimeError, match="failed installation"):
            owner.set_acceleration(True)
        assert restored and not owner.accelerated and sampler.engine is None
        assert sampler.history is original_history
        assert model.infer_action(value=3) == {"value": 3}
        assert owner.sampler is sampler
    assert not hasattr(model, "_oneflow_infer") and not hasattr(sampler, "_infer")
    with pytest.raises(RuntimeError, match="closed"):
        owner.reset()


def test_capabilities_cover_five_families_and_reject_unsupported_mode_before_import():
    matrix = capabilities()
    assert {v["family"] for v in matrix.values()} == {
        "FM / MFP",
        "GR00T N1.7",
        "Xiaomi Robotics 0",
        "Fast-WAM",
        "OpenWAM",
    }
    assert capabilities("dp") == capabilities("mfp")
    assert capabilities("fm") == capabilities("mfp")
    assert "eager" not in matrix["openwam"]["modes"]
    assert matrix["openwam"]["cpu_modes"] == []
    for backend in ("gr00t_n17", "xiaomi", "openwam"):
        with pytest.raises(ValueError, match="does not support"):
            validate_backend_mode(backend, "eager")


def test_openwam_cpu_eager_is_rejected_and_mfp_cpu_eager_executes():
    from oneflow_policy.backends.mfp import StreamingSampler as MFPSampler
    from oneflow_policy.backends.openwam import BackendConfig as OpenWAMConfig, OneFlowDenoiser

    openwam_model = Model().eval()
    openwam_sampler = OneFlowDenoiser(
        OpenWAMConfig(
            steps=4,
            advance=8,
            active_horizon=32,
            active_dim=20,
            method="oneflow",
            update="affine",
            noise_coupling="shift",
            expected_model_dtype="bfloat16",
            visual_conditioning="first_frame",
        )
    )
    with pytest.raises(ValueError, match="does not support"):
        Infer(openwam_model, "openwam", sampler=openwam_sampler, accelerate=True, mode="eager")
    assert not hasattr(openwam_model, "_oneflow_infer")

    class _ToyFlowMap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.25))

        def get_velocity(self, times, actions, conditioning):
            return (
                actions * self.scale + conditioning[:, None, :] * 0.5 + times[:, None, None] * 0.1
            )

    flow_map = _ToyFlowMap().eval()
    mfp_sampler = MFPSampler(
        flow_map,
        lambda obs, _mask: obs,
        steps=4,
        horizon=16,
        advance=4,
        method="oneflow",
        tail_noise="source",
    )
    assert "eager" in capabilities("mfp")["cpu_modes"]
    with Infer(flow_map, "mfp", sampler=mfp_sampler, accelerate=True, mode="eager") as owner:
        assert owner.accelerated and owner.mode == "eager"
        obs = torch.ones(1, 3)
        out0 = owner(torch.zeros(1, 16, 3), obs)
        out1 = owner(torch.zeros(1, 16, 3), obs)
        assert out0.shape == (1, 16, 3) and out1.shape == (1, 16, 3)


def test_options_are_not_silently_dropped_and_bad_values_leave_no_owner():
    from oneflow_policy.infer import FastWAMOptions, N17Options, XiaomiOptions
    from oneflow_policy.infer.registry import create_engine

    model = Model().eval()
    for backend, options in (("mfp", FastWAMOptions()), ("xiaomi", {}), ("fastwam", N17Options())):
        with pytest.raises((TypeError, ValueError)):
            Infer(model, backend, options=options)
        assert not hasattr(model, "_oneflow_infer")
    with pytest.raises(ValueError, match="silently ignored"):
        create_engine(
            "fastwam", model, ["cpu"], mode="eager", options=FastWAMOptions(plan="accepted")
        )
    for factory, kwargs in (
        (N17Options, {"direct_replay": "1"}),
        (N17Options, {"gemm_backends": "unknown"}),
        (N17Options, {"pixel_bf16": True}),
        (XiaomiOptions, {"packed": 1}),
        (FastWAMOptions, {"condition_overlap": "true"}),
    ):
        with pytest.raises(ValueError):
            factory(**kwargs)


def test_n17_discovers_attached_sampler_and_refuses_a_different_one():
    model = Model()
    sampler = SimpleNamespace(engine=None)
    model.action_head = SimpleNamespace(_oneflow_n17_sampler=sampler)
    with Infer(model, "gr00t_n17") as owner:
        assert owner.sampler is sampler
        assert owner("input", options={}) == (("input",), {"options": {}})
    with pytest.raises(ValueError, match="action head"):
        Infer(model, "gr00t_n17", sampler=SimpleNamespace(engine=None))


def test_describe_serializes_explicit_attention_identity():
    from oneflow_policy.infer import XiaomiOptions
    from oneflow_policy.infer.common.attention import cudnn_attention

    with Infer(Model().eval(), "xiaomi", options=XiaomiOptions(attention=cudnn_attention)) as owner:
        description = json.loads(json.dumps(owner.describe()))
        assert description["options"]["attention"].endswith(".cudnn_attention")


@pytest.mark.parametrize("bad_validation", [{"status": "failed"}, None, {"status": "not_run"}])
def test_timing_refuses_invalid_correctness_and_cleans_up(bad_validation):
    cleanup, requests = [], []
    owner = SimpleNamespace(
        accelerated=True, sampler=SimpleNamespace(steps=4), close=lambda: cleanup.append("owner")
    )
    case = BenchmarkCase(
        owner,
        lambda: requests.append(True),
        lambda: None,
        {},
        lambda: cleanup.append("factory"),
        lambda: bad_validation,
    )
    with pytest.raises(ValueError):
        sweep(
            lambda *args: case,
            steps=(4,),
            warmup=1,
            samples=1,
            synchronize=lambda: None,
            require_validation=True,
        )
    assert not requests and cleanup == ["owner", "factory"]


def test_factory_cleanup_runs_even_when_owner_close_fails():
    cleanup = []

    def fail():
        raise RuntimeError("close failed")

    owner = SimpleNamespace(accelerated=False, close=fail)
    case = BenchmarkCase(owner, lambda: None, lambda: None, {}, lambda: cleanup.append(True))
    with pytest.raises(RuntimeError, match="close failed"):
        sweep(lambda *args: case, steps=(4,), synchronize=lambda: None)
    assert cleanup


def test_completed_sweep_rows_survive_a_later_failure():
    rows = []

    def factory(n, options):
        if n == 8:
            raise RuntimeError("second case failed")
        owner = SimpleNamespace(
            accelerated=True,
            sampler=SimpleNamespace(steps=n),
            close=lambda: None,
            describe=lambda: {},
        )
        return BenchmarkCase(owner, lambda: None, lambda: None, {})

    with pytest.raises(RuntimeError, match="second case failed"):
        sweep(
            factory,
            steps=(4, 8),
            warmup=1,
            samples=1,
            synchronize=lambda: None,
            on_result=rows.append,
        )
    assert [row["steps"] for row in rows] == [4]


def test_n17_cleanup_attempts_every_hook_after_a_restore_failure():
    from oneflow_policy.infer.gr00t.owner import N17InferEngine

    engine = N17InferEngine(SimpleNamespace(), SimpleNamespace(), mode="cuda_graph")
    restored = []

    def fail():
        raise RuntimeError("restore failed")

    engine.restores = [lambda: restored.append(True), fail]
    with pytest.raises(RuntimeError, match="restore failed"):
        engine.close()
    assert restored and not engine.restores
    engine.close()


def test_benchmark_module_entry_uses_canonical_case_identity(monkeypatch):
    import runpy
    from oneflow_policy.infer import benchmark

    called = []
    monkeypatch.setattr(benchmark, "main", lambda: called.append(True) or 0)
    with pytest.warns(RuntimeWarning, match="found in sys.modules"):
        with pytest.raises(SystemExit) as result:
            runpy.run_module("oneflow_policy.infer.benchmark", run_name="__main__")
    assert result.value.code == 0 and called == [True]


def test_exclusive_timing_guard_uses_actual_uuid_and_rejects_foreign_context(monkeypatch):
    import os
    import subprocess
    from oneflow_policy.infer.benchmark import exclusive_gpu_guard

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index: SimpleNamespace(uuid="GPU-test-device")
    )
    rows = [f"GPU-test-device, {os.getpid()}", "GPU-other-device, 7"]
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "\n".join(rows))
    guard = exclusive_gpu_guard()
    rows.append("GPU-test-device, 9999999")
    with pytest.raises(RuntimeError, match="foreign contexts"):
        guard()


def test_benchmark_report_stays_at_requested_path_when_factory_changes_cwd(monkeypatch, tmp_path):
    import os
    from oneflow_policy.infer import benchmark

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ONEFLOW_INFER_ENABLED", "1")
    (tmp_path / "options.json").write_text("{}")
    native = tmp_path / "native"
    native.mkdir()
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test GPU")

    def changing_cwd(*args, **kwargs):
        assert "ONEFLOW_INFER_ENABLED" not in os.environ
        monkeypatch.chdir(native)
        kwargs["on_result"]({"steps": 4, "correctness": {"status": "passed"}})
        raise RuntimeError("later row failed")

    monkeypatch.setattr(benchmark, "sweep", changing_cwd)
    with pytest.raises(RuntimeError, match="later row failed"):
        benchmark.main(
            ["--factory", "math:ceil", "--options", "options.json", "--output", "report.json"]
        )
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "failed" and report["results"][0]["steps"] == 4
    assert not (native / "report.json").exists()
    assert os.environ["ONEFLOW_INFER_ENABLED"] == "1"


def test_set_acceleration_restores_previous_mode_on_switch_failure(monkeypatch):
    from contextlib import nullcontext
    import oneflow_policy.infer.engine as public

    model = Model().eval()
    monkeypatch.setattr(
        model, "parameters", lambda: iter([SimpleNamespace(device=torch.device("cuda:0"))])
    )
    monkeypatch.setattr(Infer, "_device_context", lambda self: nullcontext())
    sampler = SimpleNamespace(
        engine=None,
        history=object(),
        config=SimpleNamespace(expected_model_dtype="bfloat16"),
        sample=lambda *args, **kwargs: (args, kwargs),
        reset=lambda: None,
    )
    model._oneflow_sampler = sampler
    installed = []

    def create(backend, target_model, devices, *, mode="auto", sampler=None, **kwargs):
        del backend, target_model, devices, sampler, kwargs

        def install():
            if mode == "model_deep":
                raise RuntimeError("switch failed")
            installed.append(mode)

        return SimpleNamespace(mode=mode, install=install, close=lambda: None)

    monkeypatch.setattr(public, "create_engine", create)
    with Infer(model, "fastwam", sampler=sampler, accelerate=True, mode="cuda_graph") as owner:
        assert owner.accelerated and owner.mode == "cuda_graph"
        with pytest.raises(RuntimeError, match="switch failed"):
            owner.set_acceleration(True, mode="model_deep")
        # Previous active mode must be restored cleanly.
        assert owner.accelerated and owner.mode == "cuda_graph"
        assert installed == ["cuda_graph", "cuda_graph"]
