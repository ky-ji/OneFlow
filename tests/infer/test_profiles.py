"""Accepted performance profiles must reach the public execution owners."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from oneflow_policy.infer import Infer, N17Options
from oneflow_policy.infer.registry import create_engine, resolve_mode


def dp_objects(*, steps=8, shared=False):
    model = SimpleNamespace(
        net=type("MLP", (), {})(),
        parameters=lambda: iter([SimpleNamespace(device=torch.device("cuda:0"))]),
    )
    sampler = SimpleNamespace(
        encoder=type("MultiImageObsEncoder", (), {"share_rgb_model": shared})(),
        method="oneflow",
        horizon=16,
        advance=4,
        tail_noise="gaussian",
        steps=steps,
    )
    return model, sampler


@pytest.mark.parametrize("steps", [4, 8, 10, 20])
def test_dp_auto_installs_accepted_fp16_but_explicit_fp32_remains(monkeypatch, steps):
    from oneflow_policy.infer.mfp import deep

    model, sampler = dp_objects(steps=steps)
    monkeypatch.setattr(deep, "MFPDeepEngine", lambda *args, **kw: SimpleNamespace(**kw))
    accepted = create_engine("dp", model, ["cuda:0"], sampler=sampler)
    assert accepted.precision == "float16" and accepted.fuse_visual
    assert accepted.capture_rng and accepted.batch_copy and accepted.host_packet
    fp32 = create_engine("dp", model, ["cuda:0"], sampler=sampler, mode="model_deep_tuned")
    assert fp32.precision is None and not fp32.fuse_visual


def test_dp_auto_keeps_unsupported_protocol_and_shared_encoder_fallbacks():
    model, sampler = dp_objects(shared=True)
    assert resolve_mode("mfp", model, "auto", sampler) == "model_deep_tuned"
    for attribute, value in (
        ("method", "native"),
        ("horizon", 8),
        ("advance", 1),
        ("tail_noise", "source"),
        ("steps", 1),
    ):
        model, sampler = dp_objects()
        setattr(sampler, attribute, value)
        assert resolve_mode("mfp", model, "auto", sampler) == "model_fused"


def test_state_n8e4_auto_selects_same_fp16_request_engine_as_rgb(monkeypatch):
    from oneflow_policy.infer.mfp import deep

    model, sampler = dp_objects()
    sampler.encoder = type("MLPEncoder", (), {})()
    assert resolve_mode("mfp", model, "auto", sampler) == "model_deep_fp16"
    monkeypatch.setattr(deep, "MFPDeepEngine", lambda *args, **kw: SimpleNamespace(**kw))
    accepted = create_engine("dp", model, ["cuda:0"], sampler=sampler)
    assert accepted.precision == "float16"
    assert accepted.capture_rng and accepted.batch_copy and accepted.host_packet
    for attribute, value in (("method", "native"), ("advance", 8), ("steps", 4)):
        previous = getattr(sampler, attribute)
        setattr(sampler, attribute, value)
        assert resolve_mode("mfp", model, "auto", sampler) == "model_fused"
        setattr(sampler, attribute, previous)


def test_n17_accepted_profile_enables_all_optimizations_and_supports_overrides():
    accepted = N17Options.accepted()
    for name in (
        "direct_replay",
        "small_attention",
        "inductor_adaln",
        "packed_cross_kv",
        "packed_backbone",
        "input_transfer",
        "processor_metadata",
        "gpu_pixels",
        "pixel_bf16",
        "fast_images",
        "fast_collator",
        "queued_commit",
        "cpu_action",
        "borrow_outputs",
        "compile_sampler",
        "broadcast_context",
    ):
        assert asdict(accepted)[name] is True
    assert accepted.sdpa_backend == "cudnn" and accepted.gemm_backends == "ATEN"
    assert not N17Options.accepted(cpu_action=False).cpu_action
    assert not N17Options().cpu_action
    with pytest.raises(ValueError, match="boolean"):
        N17Options.accepted(compile_sampler="true")


def test_n17_owner_wires_profile_into_pipeline_and_restores_hooks(monkeypatch):
    from oneflow_policy.infer.gr00t import n17, n17_backbone, n17_pipeline
    from oneflow_policy.infer.gr00t.n17_options import current_options
    from oneflow_policy.infer.gr00t.owner import N17InferEngine

    class Backbone:
        def forward(self, value):
            return value

    class Head:
        model = SimpleNamespace(attend_text_every_n_blocks=2)

        def _encode_features(self, value):
            return value

    class Model:
        def __init__(self):
            self.backbone, self.action_head = Backbone(), Head()

        def get_action(self, value):
            return ("native", value)

    model = Model()
    seen = {}
    options = N17Options.accepted(
        input_transfer=False,
        processor_metadata=False,
        gpu_pixels=False,
        pixel_bf16=False,
        fast_images=False,
        fast_collator=False,
    )

    def velocity(*args, **kwargs):
        seen["velocity"] = kwargs
        return SimpleNamespace(executors={}, warm_executors={}, time_grids={})

    def backbone(target, **kwargs):
        seen["backbone"] = kwargs
        return target.forward, SimpleNamespace()

    def feature(target, **kwargs):
        seen["features"] = kwargs
        return target._encode_features, SimpleNamespace()

    def execute(pipeline, value, request_options=None):
        assert current_options() is options
        return (
            pipeline.queued_commit,
            pipeline.cpu_action,
            pipeline.borrow_outputs,
            pipeline.compile_sampler,
            pipeline.broadcast_context,
            value,
        )

    monkeypatch.setattr(n17, "N17VelocityEngine", velocity)
    monkeypatch.setattr(n17_backbone, "install_static_backbone", backbone)
    monkeypatch.setattr(n17, "install_feature_encoder", feature)
    monkeypatch.setattr(n17_pipeline.N17PipelineEngine, "__call__", execute)
    engine = N17InferEngine(model, SimpleNamespace(), mode="model_deep_tuned", options=options)
    engine.install()
    try:
        assert model.get_action(17) == (True, True, True, True, True, 17)
        assert seen["velocity"]["packed_cross_kv"]
        assert seen["backbone"] == {"compile": True, "packed": True}
        owner = object.__new__(Infer)
        owner.sampler = SimpleNamespace()
        owner.options = options
        owner._engine, owner._mode = engine, "model_deep_tuned"
        owner.backend, owner.requested_mode = "gr00t_n17", "auto"
        assert owner.describe()["options"] == asdict(options)
    finally:
        engine.close()
    assert model.get_action(17) == ("native", 17)
    assert "get_action" not in model.__dict__
    assert "forward" not in model.backbone.__dict__
    assert "_encode_features" not in model.action_head.__dict__


@pytest.mark.parametrize(
    "mode,options,message",
    [
        ("cuda_graph", N17Options(borrow_outputs=True), "warm graph"),
        ("model_deep", N17Options(compile_sampler=True), "model_deep_tuned"),
        ("model_deep_tuned", N17Options(packed_cross_kv=True), "alternate"),
    ],
)
def test_n17_incompatible_pipeline_settings_fail_before_install(mode, options, message):
    from oneflow_policy.infer.gr00t.owner import N17InferEngine

    model = SimpleNamespace(action_head=SimpleNamespace(model=SimpleNamespace()))
    engine = N17InferEngine(model, SimpleNamespace(), mode=mode, options=options)
    with pytest.raises(ValueError, match=message):
        engine.install()
    assert not engine.restores and engine.velocity_engine is None
