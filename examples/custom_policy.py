"""Wrap a custom PyTorch flow policy with OneFlow and verify fixed-point convergence.

Demonstrates both ascending time schedules (t in [0, 1], e.g. FM / XR0 / GR00T N1.7)
and descending noise schedules (sigma_0 > ... > sigma_N = 0, e.g. Fast-WAM / OpenWAM).
"""

import torch
import torch.nn as nn

from oneflow_policy.samplers import OneFlowSampler


class ToyFlowPolicy(nn.Module):
    """Small pretrained-style velocity network v_theta(X, t, obs)."""

    def __init__(self, obs_dim: int = 8, action_dim: int = 7, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + action_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, actions: torch.Tensor, times: torch.Tensor, obs: torch.Tensor):
        horizon = actions.shape[1]
        t_feat = times[:, None, None].expand(-1, horizon, 1)
        obs_feat = obs[:, None, :].expand(-1, horizon, -1)
        return self.net(torch.cat((actions, t_feat, obs_feat), dim=-1))


@torch.no_grad()
def main():
    torch.manual_seed(0)
    policy = ToyFlowPolicy().eval()
    steps, horizon, execute_steps, action_dim = 8, 16, 4, 7

    # 1. Ascending time schedule: 0 = t_0 < ... < t_N = 1
    sampler = OneFlowSampler(policy, steps=steps, horizon=horizon, execute_steps=execute_steps)
    obs = torch.randn(1, 8)
    init_noise = torch.randn(1, horizon, action_dim)

    cold_action = sampler.step(obs, noise=init_noise)
    assert sampler.last_stats["nfe"] == steps

    # Fixed observation and E = 0 recovers the exact sequential trajectory as a fixed point
    fixed_action = sampler.step(obs, noise=torch.zeros_like(init_noise), execute_steps=0)
    assert sampler.last_stats["nfe"] == 1
    max_diff = (fixed_action - cold_action).abs().max().item()
    print(f"[Ascending t]  cold NFE={steps}, warm NFE=1, fixed-point diff={max_diff:.2e}")

    # Rolling closed-loop steps with E = 4
    for k in range(1, 4):
        obs_k = obs + 0.05 * k
        action_k = sampler.step(obs_k, noise=torch.randn(1, horizon, action_dim))
        print(
            f"[Ascending t]  replan k={k}  warm NFE={sampler.last_stats['nfe']}  "
            f"executed_chunk={tuple(action_k[:, :execute_steps].shape)}"
        )

    # 2. Descending noise schedule: sigma_0 > ... > sigma_N = 0 (WAM convention)
    u = torch.linspace(1.0, 0.0, 11)
    sigmas = 5.0 * u / (1.0 + 4.0 * u)
    wam_sampler = OneFlowSampler(
        policy,
        steps=10,
        horizon=32,
        execute_steps=8,
        schedule=sigmas,
    )
    wam_action = wam_sampler.step(obs, noise=torch.randn(1, 32, action_dim))
    wam_warm = wam_sampler.step(obs, noise=torch.randn(1, 32, action_dim))
    print(
        f"[Descending σ] cold shape={tuple(wam_action.shape)}  "
        f"warm NFE={wam_sampler.last_stats['nfe']}  warm shape={tuple(wam_warm.shape)}"
    )


if __name__ == "__main__":
    main()
