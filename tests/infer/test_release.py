"""Release contracts: one owner, bounded graphs and reproducible N sweeps."""

from types import SimpleNamespace
import json

import pytest
import torch

from oneflow_policy.backends.fastwam import BackendConfig, StreamingSampler
from oneflow_policy.infer import Infer
from oneflow_policy.infer.common.shapes import ShapeGraphForward
from oneflow_policy.infer.registry import resolve_mode


@pytest.mark.parametrize("steps", [4, 8, 10, 20])
def test_fastwam_bf16_sweep_retains_stage_count_and_scan(steps):
    from oneflow_policy.infer.fastwam.deep import FastWAMDeepEngine
    from oneflow_policy.core.scan import AffineScan

    config = BackendConfig(steps=steps, expected_model_dtype="bfloat16")
    sampler = StreamingSampler(config)
    model = SimpleNamespace(torch_dtype=torch.bfloat16)
    assert resolve_mode("fastwam", model, "auto", sampler) == "model_deep_tuned"
    engine = object.__new__(FastWAMDeepEngine)
    engine.dtype = torch.bfloat16
    engine.full_scan = AffineScan(torch.linspace(1, 0, steps + 1))
    engine._image_attention = False
    engine.full_scale = None
    engine.image_vae = SimpleNamespace(original=lambda image, scale: image)
    engine.model = SimpleNamespace(
        _append_proprio_to_context=lambda **kw: (kw["context"], kw["context_mask"])
    )
    calls = []

    def joint(frame, actions, times, *args):
        calls.append(tuple(actions.shape))
        return torch.ones_like(actions) * 0.125

    engine._joint = joint
    source = torch.randn(1, 32, 14)
    history = torch.randn(steps + 1, 1, 32, 14)
    actual, candidates, velocity = engine._request(
        torch.zeros(1, 3, 2, 2),
        torch.zeros(1, 14),
        torch.zeros(1, 1, 4),
        torch.ones(1, 1),
        source,
        history,
        torch.linspace(1, 0, steps + 1)[:-1],
        torch.full((steps,), -1 / steps),
        True,
    )
    from oneflow_policy.core.alignment import align_trajectory
    from oneflow_policy.samplers.oneflow import update_trajectory

    remaining, _, _ = engine.full_scan.tensors(source)
    expected_candidates = align_trajectory(
        history, source, remaining, 8, 32, dtype=engine.full_scan.dtype
    )
    expected = update_trajectory(
        engine.full_scan, expected_candidates, velocity, "affine", velocity_sign=-1
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(candidates, expected_candidates)
    assert actual.shape == (steps + 1, 1, 32, 14)
    assert calls == [(steps, 32, 14)]
    assert torch.equal(actual[0], candidates[0])


def test_shape_buckets_bound_memory_without_padding_or_stale_values(monkeypatch):
    import oneflow_policy.infer.common.shapes as shapes

    class Graph:
        def __init__(self, forward, pool=None):
            self.forward = forward
            self.captures = self.replays = 0
            self.key = None

        def clear(self):
            self.key = None

        def __call__(self, **kwargs):
            key = kwargs["source"].shape
            self.captures += key != self.key
            self.key = key
            self.replays += 1
            return self.forward(**kwargs).clone()

    monkeypatch.setattr(shapes, "GraphForward", Graph)
    engine = ShapeGraphForward(lambda source: source * 2, stages=lambda kw: len(kw["source"]))
    first = engine(source=torch.ones(4, 3))
    for n in (8, 10, 20, 4, 7, 8, 21):
        actual = engine(source=torch.full((n, 3), 3.0))
        assert actual.shape == (n, 3) and (actual == 6).all()
    assert (first == 2).all()
    assert set(engine.slots) == {4, 8, 10, 20}
    assert engine.slots[4].captures == 1
    assert engine.slots[8].captures == 3
    assert engine.eager_calls == 1
    engine.clear()
    assert not engine.slots


def test_n17_options_are_scoped_and_do_not_mutate_environment(monkeypatch):
    from oneflow_policy.infer.gr00t.n17_options import N17Options, current_options, option_scope

    monkeypatch.setenv("ONEFLOW_N17_GEMM_BACKENDS", "TRITON")
    one, two = N17Options(gemm_backends="ATEN"), N17Options(gemm_backends="ATEN,TRITON")
    with option_scope(one):
        assert current_options() is one
        with pytest.raises(RuntimeError):
            with option_scope(two):
                assert current_options() is two
                raise RuntimeError("fail")
        assert current_options() is one
    assert current_options().gemm_backends == "TRITON"


def test_n17_install_failure_restores_exact_attributes(monkeypatch):
    from oneflow_policy.infer.gr00t.owner import N17InferEngine
    from oneflow_policy.infer.gr00t.n17_options import N17Options
    from oneflow_policy.infer.gr00t import n17, n17_backbone

    class Backbone:
        def forward(self, value):
            return value

    model = SimpleNamespace(
        backbone=Backbone(), action_head=SimpleNamespace(model=SimpleNamespace())
    )

    def install(backbone, **kwargs):
        backbone.forward = lambda value: value + 1
        raise RuntimeError("construction failed")

    monkeypatch.setattr(
        n17,
        "N17VelocityEngine",
        lambda *a, **kw: SimpleNamespace(executors={}, warm_executors={}, time_grids={}),
    )
    monkeypatch.setattr(n17_backbone, "install_static_backbone", install)
    engine = N17InferEngine(
        model, SimpleNamespace(), mode="model_deep", options=N17Options(input_transfer=False)
    )
    with pytest.raises(RuntimeError, match="construction failed"):
        try:
            engine.install()
        except BaseException:
            engine.close()
            raise
    assert "forward" not in model.backbone.__dict__
    assert model.backbone.forward(3) == 3
    engine.close()


def test_xiaomi_switch_keeps_sampler_history_and_native_call(monkeypatch):
    from oneflow_policy.backends.xiaomi import (
        BackendConfig as XiaomiConfig,
        StreamingSampler as XiaomiSampler,
    )
    from oneflow_policy.backends.xiaomi_model import ModelAdapter
    import oneflow_policy.infer.engine as public

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.dtype = torch.bfloat16

    model = Model().eval()
    sampler = XiaomiSampler(XiaomiConfig())
    sampler.history = torch.arange(3)
    original_history = sampler.history
    monkeypatch.setattr(
        ModelAdapter, "__call__", lambda self, value: ("native", value, self.sampler)
    )

    class Engine:
        def __call__(self, value):
            return "accelerated", value, sampler

        def close(self):
            self.closed = True

    monkeypatch.setattr(public, "create_engine", lambda *a, **kw: Engine())
    with Infer(model, "xiaomi", sampler=sampler, mode="eager") as owner:
        assert owner(1) == ("native", 1, sampler)
        owner.set_acceleration(True)
        engine = owner.engine
        assert owner(2) == ("accelerated", 2, sampler)
        owner.set_acceleration(False)
        assert engine.closed and owner(3) == ("native", 3, sampler)
        assert sampler.history is original_history
    assert not hasattr(sampler, "_infer")


def test_frozen_plan_has_no_machine_paths_and_rejects_other_runtimes():
    from oneflow_policy.infer.fastwam.fixed import accepted_plan, validate_runtime

    plan = accepted_plan()
    assert "/data" not in json.dumps(plan)
    args = dict(
        torch_version=plan["torch"], triton_version=plan["triton"], capability=(8, 0), sms=108
    )
    validate_runtime(plan, **args)
    with pytest.raises(ValueError, match="Use portable"):
        validate_runtime(plan, **{**args, "torch_version": "new-version"})
    with pytest.raises(ValueError, match="Use portable"):
        validate_runtime(plan, **{**args, "sms": 14})


def test_installed_sweep_verifies_n_records_actual_owner_and_closes_on_failure():
    from oneflow_policy.infer.benchmark import BenchmarkCase, sweep

    owners = []

    def factory(n, options):
        owner = SimpleNamespace(
            accelerated=True,
            sampler=SimpleNamespace(config=SimpleNamespace(steps=n)),
            describe=lambda: {"mode": "model_deep_tuned"},
        )
        owner.close = lambda: setattr(owner, "closed", True)
        owners.append(owner)
        return BenchmarkCase(owner, lambda: None, lambda: None, {"test": True})

    ticks = iter(range(100))
    result = sweep(
        factory, warmup=1, samples=2, synchronize=lambda: None, clock=lambda: next(ticks)
    )
    assert [r["steps"] for r in result] == [4, 8, 10, 20]
    assert all(r["median_ms"] == 1000 for r in result)
    assert all(o.closed for o in owners)

    def broken(n, options):
        case = factory(n, options)
        case.infer.sampler.config.steps += 1
        return case

    with pytest.raises(ValueError, match="requested N"):
        sweep(broken, warmup=1, samples=1, synchronize=lambda: None)
    assert owners[-1].closed


@pytest.mark.parametrize("steps", [4, 8, 10, 20])
def test_fastwam_config_accepts_entire_n_sweep(steps):
    from oneflow_policy.config import validate_config, backend_config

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
        numerics=dict(model_dtype="bfloat16", accumulation_dtype="float32"),
    )
    assert backend_config(validate_config(config)).steps == steps


@pytest.mark.parametrize("steps", [4, 8, 10, 20])
def test_explicit_table_protocol_preserves_bf16_cold_and_fp32_warm(steps):
    from oneflow_policy.backends.fastwam import action_sigma_grid

    scheduler = SimpleNamespace(num_train_timesteps=1000, step=lambda v, dt, x: x + v * dt)
    grid = torch.linspace(1, 0, steps + 1)
    times, deltas = (grid[:-1] * 1000).bfloat16(), (grid[1:] - grid[:-1]).bfloat16()
    sampler = StreamingSampler(
        BackendConfig(steps=steps, expected_model_dtype="bfloat16", protocol="robotwin50")
    )
    source = torch.randn(1, 32, 14).bfloat16()

    def velocity(x, t):
        return (x.bfloat16() * 0.1).bfloat16()

    sampler.sample(source, times, deltas, velocity, scheduler)
    assert sampler.history.dtype == torch.bfloat16
    sampler.sample(source, times, deltas, velocity, scheduler)
    assert sampler.history.dtype == torch.float32
    assert sampler.last_metrics["action_rows"] == steps
    robotwin_grid = action_sigma_grid(times, deltas, scheduler, protocol="robotwin50")
    assert torch.equal(robotwin_grid[:-1], times.float() / 1000)
    assert BackendConfig().protocol == "native_delta"


def test_fixed_projection_falls_back_without_loading_libraries_for_unknown_shapes():
    from oneflow_policy.infer.fastwam.fixed import FixedLinear

    projection = FixedLinear(
        torch.nn.functional.linear, {(320, 7, 5, True): dict(packed=True, index=2)}, None
    )
    weights, bias = torch.randn(7, 5), torch.randn(7)
    value = torch.randn(256, 5)
    torch.testing.assert_close(
        projection(value, weights, bias), torch.nn.functional.linear(value, weights, bias)
    )
    assert not projection.plans
