"""Owned reduced-precision execution; checkpoint and FP32 solver stay intact."""

import copy
from types import SimpleNamespace
import torch
from oneflow_policy.infer.mfp.ops import MFPVelocity
from oneflow_policy.infer.mfp.rgb import ParallelRGB


class Projection(torch.nn.Module):
    def __init__(self, native, dtype):
        super().__init__()
        self.register_buffer("weight", native.weight.detach().to(dtype))
        self.register_buffer(
            "bias", native.bias.detach().to(dtype) if native.bias is not None else None
        )

    def forward(self, value):
        return torch.nn.functional.linear(
            value.to(self.weight.dtype), self.weight, self.bias
        ).float()


class Visual(torch.nn.Module):
    def __init__(self, native, dtype, *, fused=False):
        super().__init__()
        self.dtype = dtype
        owned = copy.deepcopy(native).to(dtype=dtype, memory_format=torch.channels_last)
        if fused:
            from oneflow_policy.infer.mfp.convolution import install as install_convolutions
            from oneflow_policy.infer.mfp.resnet import install as install_resnet
            from oneflow_policy.infer.mfp.projection import VisualProjection

            install_convolutions(owned)
            install_resnet(owned)
            owned.mlp = VisualProjection(owned.mlp)
        self.operator = ParallelRGB(
            owned, compile_models=True, autotune=True, layout_optimization=True
        )
        self.eval()

    def forward(self, obs, mask=None):
        with torch.autocast("cuda", dtype=self.dtype):
            result = self.operator(obs, mask)
        return result.float()


class State(torch.nn.Module):
    """Own and compile the native state MLP under the RGB autocast policy."""

    def __init__(self, native, dtype):
        super().__init__()
        self.dtype = dtype
        owned = copy.deepcopy(native).to(dtype=dtype).eval()
        self.operator = torch.compile(
            owned,
            fullgraph=True,
            options={
                "max_autotune": True,
                "triton.cudagraphs": False,
                "layout_optimization": True,
            },
        )
        self.eval()

    def forward(self, obs, mask=None):
        with torch.autocast("cuda", dtype=self.dtype):
            result = self.operator(obs, mask)
        return result.float()


def velocity(flow_map, dtype):
    # Copy only the native network. The public model may already have an Infer
    # owner with locks, and must retain its original parameters and precision.
    network = copy.deepcopy(flow_map.net)

    def install(module):
        for name, child in tuple(module.named_children()):
            if isinstance(child, torch.nn.Linear):
                module._modules[name] = Projection(child, dtype)
            else:
                install(child)

    install(network)
    return MFPVelocity(SimpleNamespace(net=network))
