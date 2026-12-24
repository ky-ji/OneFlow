"""Channels-last GroupNorm epilogues for the owned reduced-precision RGB encoder."""

import torch
import triton
import triton.language as tl


@triton.jit
def _load_value(X, address, valid, TOTAL: tl.constexpr, SPLIT: tl.constexpr, DTYPE: tl.constexpr):
    if SPLIT:
        value = tl.full(address.shape, 0, tl.float32)
        for part in range(SPLIT):
            value += tl.load(X + part * TOTAL + address, valid, other=0)
        return value.to(DTYPE).to(tl.float32)
    return tl.load(X + address, valid, other=0).to(tl.float32)


@triton.jit
def _moments(
    X,
    P,
    S: tl.constexpr,
    C: tl.constexpr,
    G: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    k = tl.arange(0, BLOCK) + part * BLOCK
    count = tl.minimum(BLOCK, S * (C // G) - part * BLOCK)
    address = (row // G) * S * C + (k // (C // G)) * C + (row % G) * (C // G) + k % (C // G)
    x = tl.load(X + address, k < S * (C // G), other=0).to(tl.float32)
    mean = tl.sum(x, 0) / count
    delta = tl.where(k < S * (C // G), x - mean, 0.0)
    m2 = tl.sum(delta * delta, 0)
    tl.store(P + (row * PARTS + part) * 2, mean)
    tl.store(P + (row * PARTS + part) * 2 + 1, m2)


@triton.jit
def _apply(
    X,
    W,
    B,
    R,
    P,
    Y,
    YH,
    DUAL: tl.constexpr,
    S: tl.constexpr,
    C: tl.constexpr,
    G: tl.constexpr,
    EPS: tl.constexpr,
    RESIDUAL: tl.constexpr,
    RELU: tl.constexpr,
    PARTS: tl.constexpr,
    STAT_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
    REDUCE: tl.constexpr,
    TOTAL: tl.constexpr,
    CONV_SPLIT: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    n = S * (C // G)
    if PARTS == 0:
        k = tl.arange(0, REDUCE)
        address = (row // G) * S * C + (k // (C // G)) * C + (row % G) * (C // G) + k % (C // G)
        x = _load_value(X, address, k < n, TOTAL, CONV_SPLIT, W.dtype.element_ty)
        mean = tl.sum(x, 0) / n
        delta = tl.where(k < n, x - mean, 0.0)
        var = tl.sum(delta * delta, 0) / n
    else:
        p = tl.arange(0, REDUCE)
        count = tl.minimum(STAT_BLOCK, n - p * STAT_BLOCK)
        count = tl.where(p < PARTS, count, 0)
        means = tl.load(P + (row * PARTS + p) * 2, p < PARTS, other=0)
        m2 = tl.load(P + (row * PARTS + p) * 2 + 1, p < PARTS, other=0)
        mean = tl.sum(means * count, 0) / n
        var = tl.sum(m2 + (means - mean) * (means - mean) * count, 0) / n
    k = tl.arange(0, BLOCK) + part * BLOCK
    channel = (row % G) * (C // G) + k % (C // G)
    address = (row // G) * S * C + (k // (C // G)) * C + channel
    x = _load_value(X, address, k < n, TOTAL, CONV_SPLIT, W.dtype.element_ty)
    w = tl.load(W + channel, k < n, other=0).to(tl.float32)
    b = tl.load(B + channel, k < n, other=0).to(tl.float32)
    y = (x - mean) * tl.rsqrt(var + EPS) * w + b
    if RESIDUAL:
        y += tl.load(R + address, k < n, other=0).to(tl.float32)
    if RELU:
        y = tl.maximum(y, 0.0)
    tl.store(Y + address, y, k < n)
    if DUAL:
        tl.store(YH + address, y, k < n)


def group_norm(x, norm, residual=None, *, relu=False, half=False, dual=False):
    # Autocast's native GroupNorm outputs FP32, including its residual stream.
    conv_split = 0
    if isinstance(x, tuple):
        x, shape, dtype = x
        conv_split = x.shape[0]
    else:
        x = x.contiguous(memory_format=torch.channels_last)
        shape, dtype = x.shape, x.dtype
    if residual is not None:
        residual = residual.contiguous(memory_format=torch.channels_last)
    b, c, h, w = shape
    g, s = norm.num_groups, h * w
    n = s * (c // g)
    out = torch.empty_strided(
        shape, (c * s, 1, w * c, c), dtype=dtype if half else torch.float32, device=x.device
    )
    out_half = (
        torch.empty_strided(shape, (c * s, 1, w * c, c), dtype=dtype, device=x.device)
        if dual
        else torch.empty((0,), device=x.device, dtype=x.dtype)
    )
    parts = triton.cdiv(n, 4096) if n > 2048 else 0
    if conv_split and parts:
        raise ValueError("Fused split-K GroupNorm requires small spatial output")
    partials = torch.empty((b * g, max(parts, 1), 2), device=x.device, dtype=torch.float32)
    if parts:
        _moments[(b * g, parts)](
            x, partials, s, c, g, parts, 4096, num_warps=4, enable_fp_fusion=False
        )
    block = min(1024, triton.next_power_of_2(n)) if parts else triton.next_power_of_2(n)
    _apply[(b * g, triton.cdiv(n, block))](
        x,
        norm.weight,
        norm.bias,
        x if residual is None else residual,
        partials,
        out,
        out_half,
        dual,
        s,
        c,
        g,
        norm.eps,
        residual is not None,
        relu,
        parts,
        4096,
        block,
        triton.next_power_of_2(parts if parts else n),
        b * s * c,
        conv_split,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return (out, out_half) if dual else out


class Block(torch.nn.Module):
    def __init__(self, native):
        super().__init__()
        self.native = native

    def forward(self, x):
        m = self.native
        identity, half_input = x
        out = group_norm(m.conv1(half_input), m.bn1, relu=True, half=True)
        out = m.conv2(out)
        if m.downsample is not None:
            identity = group_norm(m.downsample[0](half_input), m.downsample[1])
        return group_norm(out, m.bn2, identity, relu=True, dual=True)


class ResNet(torch.nn.Module):
    def __init__(self, native):
        super().__init__()
        self.native = native
        for layer in (native.layer1, native.layer2, native.layer3, native.layer4):
            for name, block in tuple(layer.named_children()):
                if type(block).__name__ != "BasicBlock" or not isinstance(
                    block.bn1, torch.nn.GroupNorm
                ):
                    raise ValueError("RGB epilogues require native BasicBlock/GroupNorm")
                layer._modules[name] = Block(block)

    def forward(self, x):
        m = self.native
        x = group_norm(m.conv1(x), m.bn1, relu=True)
        x = m.maxpool(x)
        x = (x, x.to(m.conv1.weight.dtype))
        x, _ = m.layer4(m.layer3(m.layer2(m.layer1(x))))
        return m.fc(torch.flatten(m.avgpool(x), 1))


def install(native):
    for key in native.rgb_keys:
        native.key_model_map[key] = ResNet(native.key_model_map[key])


def supported(native):
    """Use fused arithmetic only for the native ResNet18/GN layout we validate."""
    from torchvision.models.resnet import ResNet as NativeResNet, BasicBlock

    for model in native.key_model_map.values():
        if type(model) is not NativeResNet:
            return False
        if type(model.relu) is not torch.nn.ReLU:
            return False
        stages = (model.layer1, model.layer2, model.layer3, model.layer4)
        if any(len(stage) != 2 for stage in stages):
            return False
        for stage in stages:
            for block in stage:
                if type(block) is not BasicBlock:
                    return False
                if type(block.relu) is not torch.nn.ReLU:
                    return False
        for module in model.modules():
            if module._forward_hooks or module._forward_pre_hooks:
                return False
            if isinstance(module, torch.nn.GroupNorm) and (
                not module.affine or module.num_channels // module.num_groups != 16
            ):
                return False
            if isinstance(module, torch.nn.Conv2d) and (
                module.groups != 1
                or module.dilation != (1, 1)
                or module.padding_mode != "zeros"
                or module.bias is not None
                or module.stride[0] != module.stride[1]
                or module.padding[0] != module.padding[1]
            ):
                return False
        if not isinstance(model.bn1, torch.nn.GroupNorm) or any(
            not isinstance(b.bn1, torch.nn.GroupNorm)
            or not isinstance(b.bn2, torch.nn.GroupNorm)
            or b.downsample is not None
            and (len(b.downsample) != 2 or not isinstance(b.downsample[1], torch.nn.GroupNorm))
            for stage in stages
            for b in stage
        ):
            return False
    projection = native.mlp
    if any(m._forward_hooks or m._forward_pre_hooks for m in projection.modules()):
        return False
    return (
        isinstance(projection, torch.nn.Sequential)
        and len(projection) == 3
        and (
            isinstance(projection[0], torch.nn.Linear)
            and projection[0].bias is not None
            and isinstance(projection[1], torch.nn.LeakyReLU)
            and isinstance(projection[2], torch.nn.Linear)
            and projection[2].bias is not None
        )
    )
