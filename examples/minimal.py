"""Minimal self-contained demonstration of OneFlow (no checkpoints or GPU required)."""

import torch

from oneflow_policy.samplers import OneFlowSampler


def linear_flow_velocity(actions: torch.Tensor, times: torch.Tensor, target: torch.Tensor):
    """Simple linear-attraction velocity field v(X, t, o) = target - X."""
    del times
    return target[:, None, :] - actions


def main():
    sampler = OneFlowSampler(
        linear_flow_velocity,
        steps=8,
        horizon=16,
        execute_steps=4,
    )

    batch_size, horizon, action_dim = 2, 16, 3
    obs = torch.ones(batch_size, action_dim)

    for step_idx in range(3):
        noise = torch.randn(batch_size, horizon, action_dim)
        chunk = sampler.step(obs, noise=noise)
        stats = sampler.last_stats
        print(
            f"step={step_idx}  nfe={stats['nfe']}  "
            f"cold={stats['cold_slots']}  warm={stats['warm_slots']}  "
            f"action[0,0]={chunk[0, 0].round(decimals=3).tolist()}"
        )

    # Reset only slot 0 while keeping slot 1 warm in the rolling pipeline
    sampler.reset(mask=[True, False])
    chunk = sampler.step(obs, noise=torch.randn(batch_size, horizon, action_dim))
    print(f"partial reset  stats={sampler.last_stats}  shape={tuple(chunk.shape)}")


if __name__ == "__main__":
    main()
