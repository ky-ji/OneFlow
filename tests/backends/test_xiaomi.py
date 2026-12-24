"""Unit tests for the Xiaomi Robotics 0 backend and paper component ablations."""

from types import SimpleNamespace

import pytest
import torch

from oneflow_policy.backends.xiaomi import BackendConfig, StreamingSampler
from oneflow_policy.backends.xiaomi_model import (
    ModelAdapter,
    configure_processor_horizon,
    native_noise,
)


def _velocity(actions, time):
    return torch.tanh(actions * 0.2) + time * 0.05


def test_xiaomi_oneflow_cold_warm_and_updates():
    for update in ("affine", "jacobi", "euler_prefix"):
        cfg = BackendConfig(
            steps=5,
            method="oneflow",
            update=update,
            noise_coupling="shift",
            advance=1,
            active_horizon=8,
            active_dim=7,
            expected_model_dtype="float32",
        )
        sampler = StreamingSampler(cfg)
        torch.manual_seed(0)

        a0 = sampler.sample(torch.randn(1, 8, 32), _velocity)
        assert a0.shape == (1, 8, 32)
        assert sampler.last_metrics["cold"] is True
        assert sampler.last_metrics["action_forward_calls"] == 5

        a1 = sampler.sample(torch.randn(1, 8, 32), _velocity)
        assert a1.shape == (1, 8, 32)
        assert sampler.last_metrics["cold"] is False
        assert sampler.last_metrics["action_forward_calls"] == 1
        assert sampler.last_metrics["action_rows"] == 5


def test_xiaomi_component_ablations_match_paper():
    # Table 4 ablations: w/o rolling pipeline (endpoints only), w/o streaming alignment
    for kwargs in (
        {"history_representation": "endpoints"},
        {"temporal_alignment": False},
        {"steps": 1},
    ):
        cfg = BackendConfig(
            method="oneflow",
            update="affine",
            noise_coupling="shift",
            advance=1,
            active_horizon=8,
            active_dim=7,
            expected_model_dtype="float32",
            **kwargs,
        )
        sampler = StreamingSampler(cfg)
        z = torch.randn(1, 8, 32)
        sampler.sample(z, _velocity)
        if kwargs.get("history_representation") == "endpoints":
            assert sampler.history.shape[0] == 2
        out = sampler.sample(torch.randn(1, 8, 32), _velocity)
        assert out.shape == (1, 8, 32)
        assert sampler.last_metrics["action_forward_calls"] == 1


def test_xiaomi_broadcast_processor_horizon_and_adapter():
    row = torch.arange(32, dtype=torch.float32).reshape(1, 1, 32)
    processor = SimpleNamespace(
        action_config={
            "fractal_delta": {"mean": row.expand(1, 4, 32).clone(), "std": torch.ones(1, 4, 32)}
        }
    )
    configure_processor_horizon(processor, "fractal_delta", 8)
    assert processor.action_config["fractal_delta"]["mean"].shape == (1, 8, 32)
    assert processor.action_config["fractal_delta"]["std"].shape == (1, 8, 32)

    # Reject non-constant horizon statistics
    varying = torch.arange(4 * 32, dtype=torch.float32).reshape(1, 4, 32)
    bad_proc = SimpleNamespace(
        action_config={"fractal_delta": {"mean": varying, "std": torch.ones(1, 4, 32)}}
    )
    with pytest.raises(ValueError, match="horizon-dependent"):
        configure_processor_horizon(bad_proc, "fractal_delta", 8)

    class _FakeModel(torch.nn.Module):
        dtype = torch.float32

        def vlm(self, **kwargs):
            del kwargs
            return SimpleNamespace(
                position_ids=torch.zeros(3, 1, 4, dtype=torch.long),
                attention_mask=torch.ones(1, 4),
                past_key_values=[(torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 4, 4))],
            )

        def rotary_emb(self, x, pos_ids):
            del x, pos_ids
            return (torch.ones(1, 10, 4), torch.zeros(1, 10, 4))

        def state_projector(self, state):
            return state

        def dit_forward(self, *, noisy_action, t, **kwargs):
            del kwargs
            return noisy_action * 0.1 + t

    cfg = BackendConfig(
        steps=5,
        method="oneflow",
        update="affine",
        noise_coupling="shift",
        advance=1,
        active_horizon=8,
        active_dim=7,
        expected_model_dtype="float32",
    )
    adapter = ModelAdapter(_FakeModel().eval(), cfg)
    out = adapter(state=torch.zeros(1, 1, 32), action_mask=torch.ones(1, 8, 32), seed=42)
    assert out.actions.shape == (1, 8, 32)


def test_xiaomi_bf16_overflow_rejected_and_preserves_history():
    cfg = BackendConfig(
        steps=4,
        method="oneflow",
        update="affine",
        noise_coupling="shift",
        advance=1,
        active_horizon=8,
        active_dim=7,
        expected_model_dtype="bfloat16",
    )
    sampler = StreamingSampler(cfg)
    z = torch.full((1, 8, 32), 2.6e38, dtype=torch.bfloat16)
    sampler.sample(z, lambda a, t: torch.zeros_like(a))
    saved = sampler.history.clone()

    # Velocity is finite in BF16 and yields finite FP32 nodes (~3.395e38 at the final stage),
    # which exceed BF16 max (~3.3895e38) when cast back to model dtype.
    def overflow_velocity(actions, times):
        mask = (times >= 0.7).to(actions.dtype)
        return torch.full_like(actions, 3.18e38) * mask

    with pytest.raises(ValueError, match="Nonfinite"):
        sampler.sample(z, overflow_velocity)
    assert torch.equal(sampler.history, saved)


def test_xiaomi_native_noise_does_not_mutate_global_rng():
    torch.manual_seed(1234)
    before = torch.get_rng_state().clone()
    mask = torch.ones(1, 8, 32, dtype=torch.float32)
    n1 = native_noise(mask, 42)
    after = torch.get_rng_state()
    n2 = native_noise(mask, 42)
    assert torch.equal(before, after)
    assert torch.equal(n1, n2)


@pytest.mark.parametrize(
    ("mode", "expected_resolved", "expected_attention"),
    [
        ("model_deep", "model_deep", "default"),
        ("model_deep_tuned", "model_deep_tuned", "cudnn"),
        ("auto", "model_deep_tuned", "cudnn"),
        ("cuda_graph", "cuda_graph", "default"),
        ("model_fused", "model_fused", "default"),
    ],
)
def test_xiaomi_replay_default_attention_matches_engine_mode(
    monkeypatch, tmp_path, mode, expected_resolved, expected_attention
):
    from contextlib import nullcontext
    import sys
    from types import ModuleType
    import numpy as np
    import oneflow_policy.backends.xiaomi_model as xiaomi_model
    import oneflow_policy.infer.xiaomi.operators as xiaomi_ops
    import oneflow_policy.infer.xiaomi.pipeline as xiaomi_pipe
    from oneflow_policy.infer import Infer
    from oneflow_policy.infer.xiaomi.replay import create_case

    obs_path = tmp_path / "obs.npz"
    np.savez(
        obs_path,
        image=np.zeros((8, 8, 3), dtype=np.uint8),
        state=np.zeros((32,), dtype=np.float32),
        instruction="pick up cup",
    )
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()

    class _FakeCudaModel:
        device = torch.device("cuda:0")
        dtype = torch.bfloat16
        training = False

        def cuda(self):
            return self

        def eval(self):
            return self

        def requires_grad_(self, flag):
            del flag
            return self

        def parameters(self):
            return iter([SimpleNamespace(device=torch.device("cuda:0"))])

    class _StubAdapter:
        def __init__(self, model, config, *, sampler=None, **kwargs):
            self.model, self.config, self.sampler = model, config, sampler
            self.init_kwargs = kwargs
            self.backbone = SimpleNamespace(executor=None)
            self.velocity_engine = SimpleNamespace(executor=None)

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoModel = SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeCudaModel())
    fake_transformers.AutoProcessor = SimpleNamespace(from_pretrained=lambda *a, **kw: object())
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    fake_pil = ModuleType("PIL")
    fake_pil.Image = SimpleNamespace(fromarray=lambda arr: arr)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)

    monkeypatch.setattr(
        xiaomi_model,
        "verify_checkpoint",
        lambda path, suite: {"robot_type": "fractal_delta", "revision": "rev"},
    )
    monkeypatch.setattr(xiaomi_model, "verify_loaded_sources", lambda m, p, r: None)
    monkeypatch.setattr(xiaomi_model, "configure_processor_horizon", lambda p, r, h: None)
    monkeypatch.setattr(xiaomi_ops, "OperatorAdapter", _StubAdapter)
    monkeypatch.setattr(xiaomi_pipe, "PipelineAdapter", _StubAdapter)
    monkeypatch.setattr(Infer, "_device_context", lambda self: nullcontext())

    case = create_case(5, {"checkpoint": str(ckpt_dir), "observation": str(obs_path), "mode": mode})
    try:
        assert case.infer.accelerated is True
        assert case.infer.mode == expected_resolved
        assert case.infer.options.attention == expected_attention
    finally:
        case.infer.close()
