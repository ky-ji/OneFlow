"""Unit tests for the FM / RoboMimic (MFP) streaming sampler."""

import pytest
import torch

from oneflow_policy.backends.mfp import StreamingSampler


class _ToyFlowMap:
    def get_velocity(self, times, actions, conditioning):
        return (
            torch.tanh(actions * 0.25 + conditioning[:, None, :] * 0.5) + times[:, None, None] * 0.1
        )


def _encoder(obs, _mask):
    return obs


def test_mfp_oneflow_cold_warm_and_partial_reset():
    sampler = StreamingSampler(
        _ToyFlowMap(), _encoder, steps=8, horizon=16, advance=4, method="oneflow"
    )
    torch.manual_seed(0)
    obs = torch.randn(2, 7)
    noise = torch.randn(2, 16, 7)

    cold = sampler.sample(noise, obs)
    assert cold.shape == (2, 16, 7)
    assert sampler.calls == 8

    # Warm step evaluates all 8 stages in a single batched pass (NFE = 1)
    before_calls = sampler.calls
    warm = sampler.sample(torch.randn(2, 16, 7), obs + 0.05)
    assert warm.shape == (2, 16, 7)
    assert sampler.calls - before_calls == 1
    assert sampler.rows == 2 * 8 + 2 * 8

    # Partial reset: slot 0 runs cold (8 calls), slot 1 runs warm (1 batched call)
    before_calls = sampler.calls
    mixed = sampler.sample(torch.randn(2, 16, 7), obs + 0.1, reset_mask=[True, False])
    assert mixed.shape == (2, 16, 7)
    assert sampler.calls - before_calls == 9


@pytest.mark.parametrize("update", ["affine", "jacobi", "euler_prefix"])
@pytest.mark.parametrize("tail_state_init", ["stage_residual", "endpoint_bridge"])
def test_mfp_updates_and_tail_inits(update, tail_state_init):
    sampler = StreamingSampler(
        _ToyFlowMap(),
        _encoder,
        steps=4,
        horizon=16,
        advance=4,
        method="oneflow",
        update=update,
        tail_noise="source",
        tail_state_init=tail_state_init,
    )
    obs = torch.ones(1, 3)
    z = torch.zeros(1, 16, 3)
    out0 = sampler.sample(z, obs)
    out1 = sampler.sample(z, obs)
    assert torch.isfinite(out0).all() and torch.isfinite(out1).all()


def test_mfp_validation_guards():
    with pytest.raises(ValueError):
        StreamingSampler(_ToyFlowMap(), _encoder, steps=3, horizon=16, advance=4, method="oneflow")
    with pytest.raises(ValueError):
        StreamingSampler(
            _ToyFlowMap(),
            _encoder,
            steps=8,
            horizon=16,
            advance=4,
            method="native",
            tail_noise="gaussian",
        )


def test_mfp_native_nonfinite_output_rejected():
    class _OverflowFlowMap:
        def get_velocity(self, times, actions, conditioning):
            del times, conditioning
            return torch.full_like(actions, 3.0e38)

    sampler = StreamingSampler(
        _OverflowFlowMap(), _encoder, steps=1, horizon=8, advance=2, method="native"
    )
    with pytest.raises(ValueError, match="Nonfinite"):
        sampler.sample(torch.full((1, 8, 3), 3.0e38), torch.zeros(1, 3))
