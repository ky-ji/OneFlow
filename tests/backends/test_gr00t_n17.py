"""Unit tests for the GR00T N1.7 backend (padded 40x132 tensor, partial reset, attach_policy)."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from oneflow_policy.backends.gr00t_n17 import N17Config, attach_policy, detach_policy


@pytest.fixture
def fake_batch_feature(monkeypatch):
    """Provide BatchFeature stub so N1.7 CPU unit tests run without transformers installed."""

    class _BatchFeature(dict):
        def __init__(self, data=None, **kwargs):
            super().__init__(data or {}, **kwargs)

    fe_mod = ModuleType("transformers.feature_extraction_utils")
    fe_mod.BatchFeature = _BatchFeature
    tr_mod = ModuleType("transformers")
    tr_mod.feature_extraction_utils = fe_mod
    monkeypatch.setitem(sys.modules, "transformers", tr_mod)
    monkeypatch.setitem(sys.modules, "transformers.feature_extraction_utils", fe_mod)


class _FakeActionHead(torch.nn.Module):
    def __init__(self, *, action_horizon=40, action_dim=132, num_steps=4):
        super().__init__()
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.num_inference_timesteps = num_steps
        self.num_timestep_buckets = 1000
        self.config = SimpleNamespace(add_pos_embed=False, use_alternate_vl_dit=False)
        self.scale = torch.nn.Parameter(torch.tensor(0.1))

    def action_encoder(self, actions, times, embodiment):
        del embodiment
        return actions + (times.to(actions.dtype) / self.num_timestep_buckets)[:, None, None] * 0.05

    def model(self, *, hidden_states, encoder_hidden_states, timestep, **kwargs):
        del encoder_hidden_states, timestep, kwargs
        return torch.tanh(hidden_states * self.scale)

    def action_decoder(self, hidden, embodiment):
        del embodiment
        return hidden

    def get_action_with_features(self, *args, **kwargs):
        del args, kwargs
        return {"action_pred": torch.zeros(1, self.action_horizon, self.action_dim)}


class _FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Identity()
        self.action_head = _FakeActionHead()


class _FakePolicy:
    def __init__(self, horizon=8):
        self.model = _FakeModel().eval()
        self.modality_configs = {"action": SimpleNamespace(delta_indices=list(range(horizon)))}

    def reset(self, options=None):
        del options
        return {"ok": True}


def _make_inputs(batch=2, dim=132):
    backbone_features = torch.ones(batch, 4, dim)
    state_features = torch.zeros(batch, 1, dim)
    embodiment_id = torch.zeros(batch, dtype=torch.long)
    backbone_out = {
        "backbone_attention_mask": torch.ones(batch, 4, dtype=torch.bool),
        "image_mask": torch.zeros(batch, 4, dtype=torch.bool),
    }
    action_in = {"state": state_features, "embodiment_id": embodiment_id}
    return backbone_features, state_features, embodiment_id, backbone_out, action_in


def test_gr00t_n17_attach_warm_and_partial_reset(fake_batch_feature):
    policy = _FakePolicy(horizon=8)
    cfg = N17Config(steps=4, active_horizon=8, execute_steps=1, update="affine")
    sampler = attach_policy(policy, method="oneflow", config=cfg)
    assert policy.model.action_head._oneflow_n17_sampler is sampler

    bf, sf, emb, backbone_out, action_in = _make_inputs(batch=2)
    res0 = policy.model.action_head.get_action_with_features(
        backbone_features=bf,
        state_features=sf,
        embodiment_id=emb,
        backbone_output=backbone_out,
        action_input=action_in,
    )
    assert res0["action_pred"].shape == (2, 40, 132)
    assert sampler.last_stats["cold_slots"] == 2
    assert sampler.last_stats["warm_slots"] == 0
    assert sampler.last_stats["velocity_calls"] == 4

    # Second call: all warm, 1 batched forward pass
    res1 = policy.model.action_head.get_action_with_features(
        backbone_features=bf,
        state_features=sf,
        embodiment_id=emb,
        backbone_output=backbone_out,
        action_input=action_in,
    )
    assert res1["action_pred"].shape == (2, 40, 132)
    assert sampler.last_stats["cold_slots"] == 0
    assert sampler.last_stats["warm_slots"] == 2
    assert sampler.last_stats["velocity_calls"] == 1
    assert sampler.last_stats["velocity_rows"] == 8

    # Partial reset via policy.reset(options={"reset_mask": ...})
    policy.reset({"reset_mask": [True, False]})
    policy.model.action_head.get_action_with_features(
        backbone_features=bf,
        state_features=sf,
        embodiment_id=emb,
        backbone_output=backbone_out,
        action_input=action_in,
    )
    assert sampler.last_stats["cold_slots"] == 1
    assert sampler.last_stats["warm_slots"] == 1

    # Duplicate attach is rejected
    with pytest.raises(ValueError, match="already attached"):
        attach_policy(policy, method="oneflow", config=cfg)


def test_gr00t_n17_rejects_rtc_inpainting_and_bad_advance(fake_batch_feature):
    policy = _FakePolicy(horizon=8)
    attach_policy(
        policy, method="oneflow", config=N17Config(steps=4, active_horizon=8, execute_steps=1)
    )
    bf, sf, emb, backbone_out, action_in = _make_inputs(batch=1)
    with pytest.raises(ValueError, match="RTC/inpainting"):
        policy.model.action_head.get_action_with_features(
            backbone_features=bf,
            state_features=sf,
            embodiment_id=emb,
            backbone_output=backbone_out,
            action_input={**action_in, "action": torch.zeros(1, 40, 132)},
        )
    with pytest.raises(ValueError, match="advance"):
        policy.model.action_head.get_action_with_features(
            backbone_features=bf,
            state_features=sf,
            embodiment_id=emb,
            backbone_output=backbone_out,
            action_input=action_in,
            options={"advance_steps": 2},
        )


def test_gr00t_n17_attach_rollback_and_detach(fake_batch_feature, monkeypatch):
    import oneflow_policy.infer as infer_pkg

    policy = _FakePolicy(horizon=8)
    original_steps = policy.model.action_head.num_inference_timesteps
    cfg = N17Config(steps=4, active_horizon=8, execute_steps=1)

    def fail_env(*args, **kwargs):
        raise RuntimeError("env attach boom")

    monkeypatch.setattr(infer_pkg, "attach_from_environment", fail_env)
    with pytest.raises(RuntimeError, match="env attach boom"):
        attach_policy(policy, method="oneflow", config=cfg)

    # All hooks and attributes must be rolled back so retrying succeeds.
    assert not hasattr(policy.model.action_head, "_oneflow_n17_sampler")
    assert "get_action_with_features" not in policy.model.action_head.__dict__
    assert "reset" not in policy.__dict__
    assert policy.model.action_head.num_inference_timesteps == original_steps

    monkeypatch.setattr(infer_pkg, "attach_from_environment", lambda *a, **kw: None)
    sampler = attach_policy(policy, method="oneflow", config=cfg)
    assert policy.model.action_head._oneflow_n17_sampler is sampler

    detach_policy(policy)
    assert not hasattr(policy.model.action_head, "_oneflow_n17_sampler")
    assert "get_action_with_features" not in policy.model.action_head.__dict__
    assert "reset" not in policy.__dict__

    # Native attach changes num_inference_timesteps, rejects double attach, and detach restores it.
    attach_policy(
        policy, method="native", config=N17Config(steps=1, active_horizon=8, execute_steps=1)
    )
    assert policy.model.action_head.num_inference_timesteps == 1
    with pytest.raises(ValueError, match="already attached"):
        attach_policy(
            policy, method="native", config=N17Config(steps=2, active_horizon=8, execute_steps=1)
        )
    detach_policy(policy)
    assert policy.model.action_head.num_inference_timesteps == original_steps
