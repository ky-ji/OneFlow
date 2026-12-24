"""Ownership, finite guards and fresh-frame reuse at the OpenWAM boundary."""

from types import SimpleNamespace
import pytest
import torch
from oneflow_policy.infer import OpenWAMOptions


def test_openwam_options_are_explicit_and_validated():
    from oneflow_policy.infer.capabilities import validate_options

    validate_options("openwam", OpenWAMOptions(), object())
    validate_options(
        "openwam",
        OpenWAMOptions(plan="accepted_v2", cutlass_include="/owned/cutlass/include"),
        object(),
    )
    for options in (
        {"plan": "guess"},
        {"early_vae": True},
        {"gpu_pixels": 1},
        {"plan": "accepted_v2"},
        {"cutlass_include": 1},
    ):
        with pytest.raises((TypeError, ValueError)):
            OpenWAMOptions(**options)
    with pytest.raises(TypeError):
        validate_options("openwam", {})


def test_openwam_plan_overlay_resolves_cleanly_without_tuning_measurements():
    from oneflow_policy.infer.openwam.fixed import _load_plan

    base = _load_plan("accepted")
    v2 = _load_plan("accepted_v2")
    assert len(base["lt"]) == len(v2["lt"])
    assert "coupled_ffn" in v2 and "coupled_ffn" not in base
    for plan in (base, v2):
        assert "validation" not in plan
        for row in plan["lt"]:
            if isinstance(row.get("selected"), dict):
                assert "ms" not in row["selected"]


def test_openwam_options_allow_default_on_non_deep_modes():
    from oneflow_policy.infer.openwam.owner import OpenWAMEngine

    # Explicit refine_graph=True on cuda_graph must fail, while default None is allowed past option check.
    with pytest.raises(ValueError, match="refine_graph=True"):
        OpenWAMEngine(
            SimpleNamespace(dtype=torch.bfloat16),
            None,
            mode="cuda_graph",
            options=OpenWAMOptions(refine_graph=True),
        )


def test_fixed_bf16_plan_rejects_other_precision_before_gpu_setup():
    from oneflow_policy.infer.openwam.owner import OpenWAMEngine

    with pytest.raises(ValueError, match="BF16"):
        OpenWAMEngine(
            SimpleNamespace(dtype=torch.float32),
            None,
            mode="model_deep_tuned",
            options=OpenWAMOptions(plan="accepted_v2", cutlass_include="/owned/cutlass/include"),
        )


def test_deferred_finite_checks_are_scoped_even_on_error():
    from oneflow_policy.core.state import collect_finite_checks, require_finite

    bad, good = torch.tensor(float("nan")), torch.ones(1)
    with collect_finite_checks() as outer:
        require_finite(good)
        with pytest.raises(RuntimeError):
            with collect_finite_checks() as inner:
                require_finite(bad)
                assert not bool(torch.stack(inner).all())
                raise RuntimeError("capture failed")
        require_finite(good)
    assert len(outer) == 2 and bool(torch.stack(outer).all())
    with pytest.raises(ValueError, match="Nonfinite"):
        require_finite(bad)


def test_rebound_function_keeps_native_globals_unchanged():
    from oneflow_policy.infer.openwam.pixels import rebound

    namespace = {"dependency": lambda x: x + 1}
    exec("def f(x, *, scale=2): return dependency(x) * scale", namespace)
    native = namespace["f"]
    changed = rebound(native, dependency=lambda x: x + 5)
    assert native(3) == 8 and changed(3) == 16 and changed(3, scale=1) == 8


@pytest.mark.parametrize("mutation", ["none", "pixels", "consumed", "owner", "vae"])
def test_early_vae_reuse_is_single_request_and_version_guarded(mutation):
    from oneflow_policy.infer.openwam.pixels import PixelPipeline, DeviceFrame

    pipeline = object.__new__(PixelPipeline)
    pipeline.closed, pipeline.consumed = False, 0
    vae = object()
    pipeline.engine = SimpleNamespace(image_vae=SimpleNamespace(vae=vae))
    pipeline.encode = SimpleNamespace(encode_video=lambda *args, **kw: "reencoded")
    pixels = torch.ones(1, 3, 1, 2, 2)
    frame = DeviceFrame(pixels, pipeline, "fresh latent", pixels._version)
    pixels._oneflow_frame = frame
    if mutation == "pixels":
        pixels.add_(1)
    elif mutation == "consumed":
        frame.consumed = True
    elif mutation == "owner":
        frame.owner = object()
    elif mutation == "vae":
        vae = object()
    assert pipeline.consume(pixels, vae=vae) == (
        "fresh latent" if mutation == "none" else "reencoded"
    )
    assert pipeline.consume(pixels, vae=vae) == "reencoded"
    assert pipeline.consumed == (mutation == "none")
