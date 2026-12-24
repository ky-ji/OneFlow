"""Velocity-only specialization of the native MFP residual MLP."""

import torch
from oneflow_policy.infer.common.wan import fused_norm


class MFPVelocity(torch.nn.Module):
    """The loaded residual MLP's velocity-only specialization, with s=t."""

    def __init__(self, flow_map):
        super().__init__()
        net = flow_map.net
        if type(net).__name__ != "MLP" or not hasattr(net, "residual_blocks"):
            raise ValueError("This specialization requires the actual MFP residual MLP")
        self.net = net
        for activation in [net.input_activation, *[b.activation for b in net.residual_blocks]]:
            if not isinstance(activation, torch.nn.GELU) or activation.approximate != "none":
                raise ValueError("MFP fusion requires the checkpoint's exact GELU")
        self.eval()

    def forward(self, actions, times, conditioning):
        net = self.net
        values = [actions.flatten(1)]
        if not net.disable_time_embedding:
            time = net._embed_time(times)
            values.extend((time, time))
        values.append(conditioning.flatten(1))
        hidden = fused_norm(net.input_proj(torch.cat(values, dim=-1)), net.input_norm, gelu=2)
        for block in net.residual_blocks:
            expanded = block.linear1(block.norm1(hidden))
            normalized = fused_norm(expanded, block.norm2, gelu=1)
            hidden = hidden + block.linear2(normalized)
        return net.main_output(net.final_norm(hidden)).view_as(actions)
