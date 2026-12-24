"""Model-specific Wan projections, fused norms, and single-frame VAE operators."""

import copy
import threading

import torch
from torch.nn import functional as F

from oneflow_policy.infer.common.execution import GraphForward, _module_signature


def view(module):
    result = copy.copy(module)
    result._modules = module._modules.copy()
    return result


def fused_norm(x, norm, *, rms=False, gelu=0):
    from oneflow_policy.infer.common.kernels import norm_gelu

    return norm_gelu(x, norm.weight, None if rms else norm.bias, norm.eps, rms=rms, gelu=gelu)


class WanRMSNorm(torch.nn.Module):
    def __init__(self, native):
        super().__init__()
        self.native = native
        self.eval()

    def forward(self, value):
        if value.is_cuda and value.ndim in (2, 3) and value.dtype == self.native.weight.dtype:
            return fused_norm(value, self.native, rms=True)
        return self.native(value)


class _PackedProjection(torch.nn.Module):
    def __init__(self, packed, index):
        super().__init__()
        self.packed = packed
        self.index = index
        self.eval()

    def forward(self, value):
        return self.packed(value)[self.index]


class PackedQKV(torch.nn.Module):
    """One native GEMM for Wan's three equal Q/K/V projection dimensions."""

    def __init__(self, q, k, v):
        super().__init__()
        if len({(m.in_features, m.out_features) for m in (q, k, v)}) != 1:
            raise ValueError("Wan QKV packing requires equal native projection dimensions")
        if len({m.bias is None for m in (q, k, v)}) != 1:
            raise ValueError("Wan QKV bias conventions disagree")
        self.register_buffer("weight", torch.cat([m.weight.detach() for m in (q, k, v)]))
        self.register_buffer(
            "bias", None if q.bias is None else torch.cat([m.bias.detach() for m in (q, k, v)])
        )
        self.input = self.version = self.result = None
        self.linear = F.linear
        self.eval()

    def forward(self, value):
        version = None if value.is_inference() else value._version
        # Reuse only the three projections of this forward's same intermediate.
        # Inference tensors lack version tracking and are always recomputed.
        if self.input is not value or self.version != version:
            self.result = self.linear(value, self.weight, self.bias).chunk(3, dim=-1)
            self.input, self.version = value, version
        return self.result

    def reset(self):
        self.input = self.version = self.result = None


def wan_operator_view(module, *, pack=True):
    if type(module).__name__ == "RMSNorm" and type(module).__module__.startswith(
        ("openwam.model.", "fastwam.models.wan22.")
    ):
        return WanRMSNorm(module)
    result = view(module)
    result._modules = {
        name: None if child is None else wan_operator_view(child, pack=pack)
        for name, child in module._modules.items()
    }
    # Only self-attention QKV; cross-attention K/V already uses shared condition.
    if all(isinstance(getattr(module, name, None), torch.nn.Linear) for name in ("q", "k", "v")):
        if pack and type(module).__name__ in ("SelfAttention", "ActionSelfAttention"):
            packed = PackedQKV(module.q, module.k, module.v)
            result.q, result.k, result.v = [_PackedProjection(packed, i) for i in range(3)]
    return result


def reset_packed(module):
    for child in module.modules():
        if isinstance(child, PackedQKV):
            child.reset()


class ImageCausalConv(torch.nn.Module):
    """For a single frame, only the last temporal kernel slice sees pixels."""

    def __init__(self, native):
        super().__init__()
        self.native = native
        self.register_buffer(
            "spatial_weight",
            native.weight[:, :, -1].detach().contiguous(memory_format=torch.channels_last),
        )
        self.eval()

    def forward(self, value, cache_x=None):
        module = self.native
        if (
            cache_x is None
            and value.shape[2] == 1
            and module._padding[4] == module.dilation[0] * (module.kernel_size[0] - 1)
        ):
            pixels = value[:, :, 0].contiguous(memory_format=torch.channels_last)
            return F.conv2d(
                pixels,
                self.spatial_weight,
                module.bias,
                module.stride[1:],
                (module._padding[2], module._padding[0]),
                module.dilation[1:],
                module.groups,
            ).unsqueeze(2)
        return module(value, cache_x)


def _image_model_view(module, prefix=""):
    if type(module).__name__ == "CausalConv3d" and (
        prefix.startswith("encoder.") or prefix == "conv1"
    ):
        return ImageCausalConv(module)
    result = view(module)
    result._modules = {
        name: None
        if child is None
        else _image_model_view(child, prefix + "." + name if prefix else name)
        for name, child in module._modules.items()
    }
    return result


class ImageAttention(torch.nn.Module):
    """Single-frame VAE attention with native projections and fresh Q/K/V."""

    def __init__(self, native):
        super().__init__()
        self.native = native
        self.eval()

    def forward(self, x):
        if not x.is_cuda or tuple(x.shape) != (1, 640, 1, 24, 20) or x.dtype != torch.bfloat16:
            return self.native(x)
        from oneflow_policy.infer.fastwam.kernels import image_attention

        module = self.native
        value = module.norm(x.permute(0, 2, 1, 3, 4).reshape(1, 640, 24, 20))
        q, k, v = (
            module.to_qkv(value)
            .reshape(1, 1, 1920, 480)
            .permute(0, 1, 3, 2)
            .contiguous()
            .chunk(3, dim=-1)
        )
        value = image_attention(q, k, v)
        value = value.squeeze(1).permute(0, 2, 1).reshape(1, 640, 24, 20)
        return module.proj(value).reshape(1, 1, 640, 24, 20).permute(0, 2, 1, 3, 4) + x


class ImageVAE:
    def __init__(self, native, *, guard_is_valid=None, fp32_convolution=False):
        self.native = native
        self.vae = view(native)
        self.vae.model = _image_model_view(native.model)
        if fp32_convolution:
            from oneflow_policy.infer.common.convolution import install_fp32_convolutions

            install_fp32_convolutions(self.vae.model)
            fuse_image_norms(self.vae.model)
        self.guard = _module_signature((native.model,))
        self.guard_is_valid = guard_is_valid
        self.closed = False
        self.lock = threading.RLock()
        self.original = self.vae.model.encode
        self.graph = GraphForward(lambda videos, scale: self.original(videos, scale))
        self.vae.model.encode = self.encode
        self.specialized_convolutions = sum(
            isinstance(m, ImageCausalConv) for m in self.vae.model.modules()
        )

    def encode_attention(self, videos, scale):
        """Temporarily specialize this call; default decode/cache logic stays native."""
        encoder = getattr(self.vae.model, "encoder", None)
        if (
            type(encoder).__name__ != "Encoder3d_38"
            or tuple(videos.shape) != (1, 3, 1, 384, 320)
            or videos.dtype != torch.bfloat16
            or not videos.is_cuda
        ):
            return self.original(videos, scale)
        changes = []
        try:
            for parent in list(encoder.modules()):
                for name, child in list(parent._modules.items()):
                    if (
                        type(child).__name__ == "AttentionBlock"
                        and isinstance(child.to_qkv, torch.nn.Conv2d)
                        and tuple(child.to_qkv.weight.shape) == (1920, 640, 1, 1)
                        and isinstance(child.proj, torch.nn.Conv2d)
                        and tuple(child.proj.weight.shape) == (640, 640, 1, 1)
                    ):
                        changes.append((parent, name, child))
                        parent._modules[name] = ImageAttention(child)
            return self.original(videos, scale)
        finally:
            for parent, name, child in reversed(changes):
                parent._modules[name] = child

    @torch.no_grad()
    def encode(self, videos, scale):
        with self.lock:
            if self.closed:
                raise RuntimeError("Image VAE engine is closed")
            validated = self.guard_is_valid is not None and self.guard_is_valid()
            if not validated and _module_signature((self.native.model,)) != self.guard:
                raise RuntimeError("VAE weights changed; rebuild specialized convolutions")
            if videos.shape[2] != 1 or not videos.is_cuda:
                return self.native.model.encode(videos, scale)
            scale = tuple(x.to(videos.device) if isinstance(x, torch.Tensor) else x for x in scale)
            return self.graph(videos=videos, scale=scale)

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.graph.clear()
            self.graph.forward = None
            del self.vae.model.encode
            self.vae = self.original = self.guard_is_valid = None
            self.closed = True


class ImageNormSilu(torch.nn.Module):
    def __init__(self, native):
        super().__init__()
        self.native = native
        self.eval()

    def forward(self, x):
        if not x.is_cuda or x.ndim != 5 or x.shape[2] != 1:
            return F.silu(self.native(x))
        from oneflow_policy.infer.fastwam.kernels import image_norm_silu

        return image_norm_silu(
            x,
            self.native.gamma,
            self.native.bias if isinstance(self.native.bias, torch.Tensor) else None,
            self.native.scale,
        )


def fuse_image_norms(module):
    for child in module.children():
        fuse_image_norms(child)
    if isinstance(module, torch.nn.Sequential):
        for index in range(len(module) - 1):
            norm, activation = module[index], module[index + 1]
            if (
                type(norm).__name__ == "RMS_norm"
                and norm.channel_first
                and isinstance(activation, torch.nn.SiLU)
            ):
                module[index] = ImageNormSilu(norm)
                module[index + 1] = torch.nn.Identity()
