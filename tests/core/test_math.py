"""Tests for OneFlow core math: streaming alignment, AffineScan, and parallel reconstruction."""

import pytest
import torch

from oneflow_policy.core import (
    ActionState,
    AffineScan,
    align_trajectory,
    couple_noise,
    euler_prefix,
)
from oneflow_policy.samplers import update_trajectory


def test_couple_noise_shifts_active_horizon_and_preserves_padding():
    prev = torch.arange(2 * 10 * 3, dtype=torch.float32).reshape(2, 10, 3)
    fresh = torch.full_like(prev, -1.0)
    coupled = couple_noise(prev, fresh, advance=2, horizon=8)
    assert torch.equal(coupled[:, :6], prev[:, 2:8])
    assert torch.equal(coupled[:, 6:8], fresh[:, 6:8])
    assert torch.equal(coupled[:, 8:], prev[:, 8:])


def test_streaming_alignment_stage_residual_and_endpoint_bridge():
    n, horizon, dim = 4, 8, 3
    remaining = torch.linspace(1.0, 0.0, n + 1, dtype=torch.float64)
    torch.manual_seed(7)
    traj = torch.randn(n + 1, 2, horizon, dim, dtype=torch.float64)
    fresh = torch.randn(2, horizon, dim, dtype=torch.float64)

    aligned = align_trajectory(traj, fresh, remaining, advance=2, horizon=horizon)
    assert aligned.shape == traj.shape
    # Overlapping prefix matches shifted trajectory
    assert torch.equal(aligned[1:, :, : horizon - 2], traj[1:, :, 2:horizon])
    # Source boundary matches shifted + fresh tail noise
    assert torch.equal(aligned[0, :, : horizon - 2], traj[0, :, 2:horizon])
    assert torch.equal(aligned[0, :, horizon - 2 :], fresh[:, horizon - 2 :])
    # Tail extension matches Eq. (4)-(5): R_{k-1, i} + r_i * eps_k
    for i in range(1, n + 1):
        r_i = remaining[i] / remaining[0]
        residual = traj[i, :, horizon - 1 : horizon] - r_i * traj[0, :, horizon - 1 : horizon]
        expected_tail = residual + r_i * fresh[:, horizon - 2 : horizon]
        torch.testing.assert_close(aligned[i, :, horizon - 2 : horizon], expected_tail)

    # Endpoint bridge mode interpolates from clean endpoint X_N[H - 1]
    bridged = align_trajectory(
        traj, fresh, remaining, advance=2, horizon=horizon, tail_state_init="endpoint_bridge"
    )
    for i in range(1, n + 1):
        s_i = remaining[i] / remaining[0]
        expected_tail = (1.0 - s_i) * traj[-1, :, horizon - 1 : horizon] + s_i * fresh[
            :, horizon - 2 : horizon
        ]
        torch.testing.assert_close(bridged[i, :, horizon - 2 : horizon], expected_tail)


@pytest.mark.parametrize(
    "remaining",
    [
        [1.0, 0.75, 0.5, 0.25, 0.0],
        [1.0, 0.8, 0.55, 0.2, 0.0],
        [5.0, 3.2, 1.8, 0.7, 0.0],
    ],
)
def test_affine_scan_convex_weights_and_recurrence_equivalence(remaining):
    scan = AffineScan(remaining)
    n = len(remaining) - 1
    # Lower-triangular structure and unit-sum convex weights b_i + sum_j M_ij = 1
    assert torch.allclose(torch.triu(scan.matrix, diagonal=1), torch.zeros_like(scan.matrix))
    assert (scan.matrix >= 0).all()
    assert (scan.boundary >= 0).all()
    row_sums = scan.boundary + scan.matrix.sum(dim=1)
    torch.testing.assert_close(row_sums, torch.ones(n, dtype=torch.float64))
    # Final row has b_N = 0 and M_{N, N-1} = 1 (gives X_N' = D_{N-1})
    assert scan.boundary[-1].item() == 0.0
    assert scan.matrix[-1, -1].item() == 1.0

    # Matrix product equals sequential unrolling of Eq. (8)
    torch.manual_seed(11)
    candidates = torch.randn(n + 1, 2, 6, 4, dtype=torch.float64)
    velocities = torch.randn(n, 2, 6, 4, dtype=torch.float64)
    for sign in (1, -1):
        actual = scan(candidates, velocities, velocity_sign=sign)
        r = torch.tensor(remaining, dtype=torch.float64)
        endpoints = candidates[:-1] + sign * r[:-1].view(-1, 1, 1, 1) * velocities
        unrolled = [candidates[0]]
        for i in range(n):
            alpha = r[i + 1] / r[i]
            unrolled.append(alpha * unrolled[-1] + (1.0 - alpha) * endpoints[i])
        torch.testing.assert_close(actual, torch.stack(unrolled))


def test_parallel_reconstruction_fixed_point_convergence():
    """Appendix A.2: at E=0 and fixed observation, N passes recover exact sequential Euler."""
    n = 5
    remaining = [1.0 - i / n for i in range(n + 1)]
    scan = AffineScan(remaining)
    torch.manual_seed(3)
    weight = torch.randn(4, 4, dtype=torch.float64) * 0.25
    bias = torch.randn(4, dtype=torch.float64) * 0.1

    def velocity(x, t):
        return torch.tanh(x @ weight + bias + t.view(-1, 1, 1, 1) * 0.2)

    z = torch.randn(1, 6, 4, dtype=torch.float64)
    # Exact sequential Euler reference
    seq = [z]
    for i in range(n):
        t = torch.tensor([i / n], dtype=torch.float64)
        seq.append(seq[-1] + velocity(seq[-1].unsqueeze(0), t).squeeze(0) / n)
    seq = torch.stack(seq)

    # Start from arbitrary intermediate states sharing the same source X_0 = z
    state = torch.randn(n + 1, 1, 6, 4, dtype=torch.float64)
    state[0] = z
    times = torch.tensor([i / n for i in range(n)], dtype=torch.float64)
    for _ in range(n):
        vel = velocity(state[:-1], times)
        state = scan(state, vel, velocity_sign=1)
    torch.testing.assert_close(state, seq, atol=1e-12, rtol=1e-12)


def test_update_trajectory_endpoints_and_modes():
    n = 4
    scan = AffineScan([1.0 - i / n for i in range(n + 1)])
    torch.manual_seed(19)
    candidates = torch.randn(n + 1, 2, 8, 3, dtype=torch.float32)
    velocities = torch.randn(n, 2, 8, 3, dtype=torch.float32)

    affine = update_trajectory(scan, candidates, velocities, "affine")
    jacobi = update_trajectory(scan, candidates, velocities, "jacobi")
    prefix = update_trajectory(scan, candidates, velocities, "euler_prefix")

    # Appendix A.2: Affine and Jacobi share identical immediate endpoint X_N' = D_{N-1}
    torch.testing.assert_close(affine[-1], jacobi[-1])
    # Intermediate states differ because affine propagates corrections across stages
    assert not torch.allclose(affine[2], jacobi[2])
    # Euler prefix matches cumulative velocity sum from source
    torch.testing.assert_close(prefix, euler_prefix(candidates[0], velocities))

    # Reject unknown update or nonfinite inputs
    with pytest.raises(ValueError):
        update_trajectory(scan, candidates, velocities, "unknown")
    bad = velocities.clone()
    bad[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        update_trajectory(scan, candidates, bad, "affine")

    state = ActionState(affine, torch.ones(2, dtype=torch.bool), (tuple(affine.shape),))
    assert state.valid.all()


def test_euler_prefix_nonuniform_ascending_descending_and_fp64():
    # Non-uniform ascending grid [0.0, 0.25, 1.0]: v(t) = t -> 0 + 0.25*0 + 0.75*0.25 = 0.1875
    remaining = torch.tensor([1.0, 0.75, 0.0], dtype=torch.float64)
    scan = AffineScan(remaining, dtype=torch.float64)
    source = torch.zeros(1, 4, 2, dtype=torch.float64)
    vel = torch.stack([torch.zeros_like(source), torch.full_like(source, 0.25)], dim=0)
    candidates = torch.zeros(3, 1, 4, 2, dtype=torch.float64)
    prefix = update_trajectory(scan, candidates, vel, "euler_prefix", velocity_sign=1)
    assert prefix.dtype == torch.float64
    torch.testing.assert_close(prefix[-1], torch.full_like(source, 0.1875), atol=1e-14, rtol=1e-14)

    # Non-uniform descending grid [5.0, 1.5, 0.0] with velocity_sign=-1
    sigmas = torch.tensor([5.0, 1.5, 0.0], dtype=torch.float64)
    d_scan = AffineScan(sigmas, dtype=torch.float64)
    v_desc = torch.stack([torch.full_like(source, 0.2), torch.full_like(source, 0.4)], dim=0)
    d_prefix = update_trajectory(
        d_scan, candidates, v_desc, "euler_prefix", velocity_sign=-1, sigmas=sigmas
    )
    assert d_prefix.dtype == torch.float64
    expected_mid = source - 3.5 * 0.2
    expected_end = expected_mid - 1.5 * 0.4
    torch.testing.assert_close(d_prefix[1], expected_mid, atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(d_prefix[-1], expected_end, atol=1e-14, rtol=1e-14)


def test_align_trajectory_rejects_nonpositive_initial_remaining():
    traj = torch.zeros(3, 1, 4, 2)
    fresh = torch.zeros(1, 4, 2)
    with pytest.raises(ValueError, match="positive"):
        align_trajectory(traj, fresh, torch.tensor([0.0, 0.0, 0.0]), advance=1, horizon=4)

    # Graph-safe mode (check_remaining=False) must execute pure tensor ops with no scalar host sync.
    class _NoHostSyncTensor(torch.Tensor):
        def __bool__(self):
            raise AssertionError("Host bool() sync inside CUDA graph hot path")

        def __float__(self):
            raise AssertionError("Host float() sync inside CUDA graph hot path")

        def item(self):
            raise AssertionError("Host .item() sync inside CUDA graph hot path")

    grid = torch.tensor([1.0, 0.5, 0.0]).as_subclass(_NoHostSyncTensor)
    aligned = align_trajectory(traj, fresh, grid, advance=1, horizon=4, check_remaining=False)
    assert aligned.shape == traj.shape


def test_align_trajectory_and_sampler_compatible_with_pytorch_2_1_compiler_module(monkeypatch):
    from types import ModuleType
    from oneflow_policy.samplers import OneFlowSampler

    # PyTorch 2.1 exposes `torch.compiler` without `torch.compiler.is_compiling`.
    legacy_compiler = ModuleType("torch.compiler")
    monkeypatch.setattr(torch, "compiler", legacy_compiler, raising=False)
    monkeypatch.setattr(torch, "_dynamo", ModuleType("torch._dynamo"), raising=False)

    traj = torch.randn(5, 1, 8, 3)
    fresh = torch.randn(1, 8, 3)
    aligned = align_trajectory(traj, fresh, torch.linspace(1.0, 0.0, 5), advance=2, horizon=8)
    assert aligned.shape == traj.shape

    sampler = OneFlowSampler(
        lambda actions, times, obs: (
            torch.tanh(actions * 0.25 + obs[:, None, :] * 0.5) + times[:, None, None] * 0.1
        ),
        steps=4,
        horizon=8,
        execute_steps=2,
    )
    obs = torch.randn(1, 3)
    noise = torch.randn(1, 8, 3)
    cold = sampler.step(obs, noise=noise)
    warm = sampler.step(obs, noise=torch.zeros_like(noise), execute_steps=0)
    assert sampler.last_stats == {"cold_slots": 0, "warm_slots": 1, "nfe": 1}
    torch.testing.assert_close(warm, cold, atol=1e-5, rtol=1e-5)
