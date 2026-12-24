"""Unit tests for the model-agnostic OneFlowSampler (Algorithm 1)."""

import pytest
import torch

from oneflow_policy.samplers import OneFlowSampler


def _nonlinear_velocity(actions, times, obs):
    return torch.tanh(actions * 0.3 + obs[:, None, :] * 0.5) + times[:, None, None] * 0.1


def test_oneflow_sampler_cold_warm_partial_reset_and_fixed_point():
    sampler = OneFlowSampler(_nonlinear_velocity, steps=5, horizon=8, execute_steps=2)
    torch.manual_seed(42)
    obs = torch.randn(2, 3)
    noise = torch.randn(2, 8, 3)

    # Step 0: cold initialization runs N sequential evaluations
    out0 = sampler.step(obs, noise=noise)
    assert out0.shape == (2, 8, 3)
    assert sampler.last_stats == {"cold_slots": 2, "warm_slots": 0, "nfe": 5}

    # Fixed observation + E=0 recovers exact cold trajectory in 1 batched pass
    out_fixed = sampler.step(obs, noise=torch.zeros_like(noise), execute_steps=0)
    assert sampler.last_stats == {"cold_slots": 0, "warm_slots": 2, "nfe": 1}
    torch.testing.assert_close(out_fixed, out0, atol=1e-5, rtol=1e-5)

    # Normal warm step advances E=2 with NFE=1
    out1 = sampler.step(obs + 0.1, noise=torch.randn(2, 8, 3))
    assert out1.shape == (2, 8, 3)
    assert sampler.last_stats == {"cold_slots": 0, "warm_slots": 2, "nfe": 1}

    # Partial reset: slot 0 runs cold (5 passes), slot 1 runs warm (1 batched pass)
    sampler.reset(mask=[True, False])
    out2 = sampler.step(obs + 0.2, noise=torch.randn(2, 8, 3))
    assert out2.shape == (2, 8, 3)
    assert sampler.last_stats == {"cold_slots": 1, "warm_slots": 1, "nfe": 6}


def test_oneflow_sampler_descending_sigma_schedule():
    u = torch.linspace(1.0, 0.0, 5)
    sigmas = 5.0 * u / (1.0 + 4.0 * u)
    sampler = OneFlowSampler(
        _nonlinear_velocity,
        steps=4,
        horizon=16,
        execute_steps=4,
        schedule=sigmas,
    )
    assert sampler.descending is True
    assert sampler.velocity_sign == -1

    torch.manual_seed(0)
    obs = torch.randn(1, 3)
    noise = torch.randn(1, 16, 3)
    cold = sampler.step(obs, noise=noise)
    assert sampler.last_stats["nfe"] == 4
    fixed = sampler.step(obs, noise=torch.zeros_like(noise), execute_steps=0)
    assert sampler.last_stats["nfe"] == 1
    torch.testing.assert_close(fixed, cold, atol=1e-5, rtol=1e-5)


def test_oneflow_sampler_dict_conditioning_and_validation():
    def dict_vel(actions, times, cond):
        return (
            cond["img"][:, None, :]
            + cond["state"][:, None, :]
            - actions * 0.2
            + times[:, None, None]
        )

    sampler = OneFlowSampler(dict_vel, steps=4, horizon=6, execute_steps=2, update="jacobi")
    cond = {"img": torch.ones(2, 3), "state": torch.zeros(2, 3)}
    sampler.step(cond, noise=torch.randn(2, 6, 3))
    out = sampler.step(cond, noise=torch.randn(2, 6, 3))
    assert out.shape == (2, 6, 3)
    assert sampler.last_stats["nfe"] == 1

    with pytest.raises(ValueError):
        OneFlowSampler(dict_vel, steps=0, horizon=6, execute_steps=2)
    with pytest.raises(ValueError):
        OneFlowSampler(dict_vel, steps=4, horizon=6, execute_steps=7)
    with pytest.raises(ValueError):
        OneFlowSampler(
            dict_vel, steps=4, horizon=6, execute_steps=2, schedule=[0.0, 0.5, 0.2, 0.8, 1.0]
        )


def test_oneflow_sampler_nonuniform_euler_prefix_bf16_history_and_strict_guards():
    # Non-uniform ascending grid with euler_prefix must match sequential Euler (0.1875)
    sampler = OneFlowSampler(
        lambda actions, times, obs: times[:, None, None].expand_as(actions),
        steps=2,
        horizon=4,
        execute_steps=1,
        schedule=[0.0, 0.25, 1.0],
        update="euler_prefix",
    )
    obs = torch.zeros(1, 2, dtype=torch.float64)
    z = torch.zeros(1, 4, 2, dtype=torch.float64)
    cold = sampler.step(obs, noise=z)
    warm = sampler.step(obs, noise=z, execute_steps=0)
    assert sampler.state.trajectory.dtype == torch.float64
    torch.testing.assert_close(cold, torch.full_like(z, 0.1875), atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(warm, cold, atol=1e-14, rtol=1e-14)

    # BF16 noise retains FP32 rolling history while returning BF16 actions
    bf16_sampler = OneFlowSampler(
        lambda actions, times, obs: (actions * 0.1).to(actions.dtype),
        steps=4,
        horizon=4,
        execute_steps=1,
    )
    out_bf16 = bf16_sampler.step(
        torch.zeros(1, 2, dtype=torch.bfloat16), noise=torch.randn(1, 4, 2, dtype=torch.bfloat16)
    )
    assert out_bf16.dtype == torch.bfloat16
    assert bf16_sampler.state.trajectory.dtype == torch.float32
    out_bf16_warm = bf16_sampler.step(
        torch.zeros(1, 2, dtype=torch.bfloat16), noise=torch.randn(1, 4, 2, dtype=torch.bfloat16)
    )
    assert out_bf16_warm.dtype == torch.bfloat16
    assert bf16_sampler.state.trajectory.dtype == torch.float32

    # Reject non-floating noise and empty action dimension
    with pytest.raises(ValueError, match="floating-point"):
        bf16_sampler.step(torch.zeros(1, 2), noise=torch.zeros(1, 4, 2, dtype=torch.int64))
    with pytest.raises(ValueError, match="action_dim"):
        bf16_sampler.step(torch.zeros(1, 2), noise=torch.zeros(1, 4, 0))

    # Reject integer and complex velocity outputs
    int_vel_sampler = OneFlowSampler(
        lambda actions, times, obs: torch.ones_like(actions, dtype=torch.int64),
        steps=2,
        horizon=4,
        execute_steps=1,
    )
    with pytest.raises(ValueError, match="floating-point"):
        int_vel_sampler.step(torch.zeros(1, 2), noise=torch.zeros(1, 4, 2))
    complex_vel_sampler = OneFlowSampler(
        lambda actions, times, obs: torch.complex(
            torch.ones_like(actions), torch.ones_like(actions)
        ),
        steps=2,
        horizon=4,
        execute_steps=1,
    )
    with pytest.raises(ValueError, match="floating-point"):
        complex_vel_sampler.step(torch.zeros(1, 2), noise=torch.zeros(1, 4, 2))

    # Reject broadcastable wrong velocity shape on cold step
    bad_vel_sampler = OneFlowSampler(
        lambda actions, times, obs: torch.zeros(actions.shape[0], actions.shape[1], 1),
        steps=2,
        horizon=4,
        execute_steps=1,
    )
    with pytest.raises(ValueError, match="velocity_fn must return a Tensor of shape"):
        bad_vel_sampler.step(torch.zeros(1, 3), noise=torch.zeros(1, 4, 3))

    # Padded horizon H_pad > H preserves temporal padding beyond horizon
    pad_sampler = OneFlowSampler(
        lambda actions, times, obs: torch.zeros_like(actions),
        steps=2,
        horizon=4,
        execute_steps=1,
    )
    padded = torch.arange(1 * 6 * 2, dtype=torch.float32).reshape(1, 6, 2)
    pad_out0 = pad_sampler.step(torch.zeros(1, 2), noise=padded)
    pad_out1 = pad_sampler.step(torch.zeros(1, 2), noise=torch.full_like(padded, -1.0))
    assert pad_out0.shape == (1, 6, 2) and pad_out1.shape == (1, 6, 2)
    assert torch.equal(pad_out1[:, 4:], padded[:, 4:])
