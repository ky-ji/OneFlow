"""CPU unit tests for the FM / MFP OneFlow+ engine contracts and mode resolution."""

from pathlib import Path

import torch

from oneflow_policy.backends.mfp import StreamingSampler
from oneflow_policy.infer import Infer, capabilities
from oneflow_policy.infer.mfp import host
from oneflow_policy.infer.registry import resolve_mode


class _ToyMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = type("MLP", (), {})()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def get_velocity(self, times, actions, conditioning):
        del times
        return conditioning[:, None, :] - actions


def test_mfp_auto_mode_resolution_matches_paper_precision_policy():
    model = _ToyMLP().eval()

    # State MLP encoder at H16/E4/N8 -> FP16 execution with FP32 solver accumulation
    state_enc = type("MLPEncoder", (), {"__call__": lambda self, o, m: o})()
    state_sampler = StreamingSampler(
        model, state_enc, steps=8, horizon=16, advance=4, method="oneflow"
    )
    assert resolve_mode("mfp", model, "auto", state_sampler) == "model_deep_fp16"

    # Independent-camera RGB encoder -> model_deep_fp16; shared-camera -> model_deep_tuned (FP32)
    rgb_enc = type(
        "MultiImageObsEncoder", (), {"share_rgb_model": False, "__call__": lambda self, o, m: o}
    )()
    rgb_sampler = StreamingSampler(model, rgb_enc, steps=8, horizon=16, advance=4, method="oneflow")
    assert resolve_mode("mfp", model, "auto", rgb_sampler) == "model_deep_fp16"

    shared_enc = type(
        "MultiImageObsEncoder", (), {"share_rgb_model": True, "__call__": lambda self, o, m: o}
    )()
    shared_sampler = StreamingSampler(
        model, shared_enc, steps=8, horizon=16, advance=4, method="oneflow"
    )
    assert resolve_mode("mfp", model, "auto", shared_sampler) == "model_deep_tuned"


def test_mfp_infer_owner_eager_cpu_and_host_extension_source():
    model = _ToyMLP().eval()
    sampler = StreamingSampler(
        model, lambda o, _: o, steps=4, horizon=8, advance=2, method="oneflow"
    )
    with Infer(model, "fm", sampler=sampler, accelerate=True, mode="eager") as owner:
        assert owner.backend == "mfp"
        assert owner.accelerated is True
        assert owner.mode == "eager"
        out0 = owner(torch.zeros(1, 8, 3), torch.ones(1, 3))
        out1 = owner(torch.zeros(1, 8, 3), torch.ones(1, 3))
        assert out0.shape == (1, 8, 3) and out1.shape == (1, 8, 3)
        assert sampler.calls == 5  # 4 cold + 1 warm batched pass
    assert Path(host.__file__).with_suffix(".cpp").is_file()
    assert "model_deep_fp16" in capabilities("mfp")["modes"]
