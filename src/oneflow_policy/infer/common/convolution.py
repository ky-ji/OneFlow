"""Single-frame Conv2D: FP32 activations, exact BF16 weight storage, FP32 sum."""

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BM": 32, "BN": 32, "BK": 32}, num_warps=4, num_stages=3),
        triton.Config({"BM": 32, "BN": 64, "BK": 32}, num_warps=4, num_stages=3),
        triton.Config({"BM": 64, "BN": 32, "BK": 32}, num_warps=4, num_stages=3),
        triton.Config({"BM": 64, "BN": 64, "BK": 32}, num_warps=4, num_stages=3),
        triton.Config({"BM": 32, "BN": 64, "BK": 64}, num_warps=4, num_stages=3),
        triton.Config({"BM": 64, "BN": 32, "BK": 64}, num_warps=4, num_stages=3),
        triton.Config({"BM": 64, "BN": 64, "BK": 64}, num_warps=4, num_stages=3),
    ],
    key=["C", "N", "H", "W", "OH", "OW", "KH", "KW", "SH", "SW", "XC", "XH", "XW"],
)
@triton.jit
def _conv(
    X,
    WGT,
    BIAS,
    Y,
    B: tl.constexpr,
    C: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    XB: tl.constexpr,
    XC: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    p = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    b = p // (OH * OW)
    y = p // OW % OH
    x = p % OW
    accumulator = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(C * KH * KW, BK)):
        k = start * BK + tl.arange(0, BK)
        channel = k % C
        r = k // C // KW
        s = k // C % KW
        ih = y[:, None] * SH - PH + r[None, :] * DH
        iw = x[:, None] * SW - PW + s[None, :] * DW
        valid = (
            (p[:, None] < B * OH * OW)
            & (k[None, :] < C * KH * KW)
            & (ih >= 0)
            & (ih < H)
            & (iw >= 0)
            & (iw < W)
        )
        raw = tl.load(X + b[:, None] * XB + channel[None, :] * XC + ih * XH + iw * XW, valid, 0)
        first = raw.to(tl.bfloat16)
        residual = raw - first.to(tl.float32)
        second = residual.to(tl.bfloat16)
        third = (residual - second.to(tl.float32)).to(tl.bfloat16)
        weight = tl.load(
            WGT + k[:, None] * N + n[None, :], (k[:, None] < C * KH * KW) & (n[None, :] < N), 0
        )
        accumulator = tl.dot(first, weight, accumulator)
        accumulator = tl.dot(second, weight, accumulator)
        accumulator = tl.dot(third, weight, accumulator)
    if HAS_BIAS:
        accumulator += tl.load(BIAS + n, n < N, 0)[None, :]
    tl.store(
        Y + p[:, None] * N + n[None, :], accumulator, (p[:, None] < B * OH * OW) & (n[None, :] < N)
    )


class HardwareConv2d(torch.nn.Module):
    def __init__(self, native, *, causal=False):
        super().__init__()
        self.native = native
        self.causal = causal
        original = native.native if causal else native
        weight = native.spatial_weight if causal else native.weight
        self.eligible = (
            original.groups == 1
            and original.padding_mode == "zeros"
            and not isinstance(original.padding, str)
            and weight.dtype == torch.float32
            and torch.equal(weight, weight.to(torch.bfloat16).float())
        )
        self.register_buffer(
            "packed",
            weight.detach().permute(2, 3, 1, 0).contiguous().to(torch.bfloat16)
            if self.eligible
            else None,
            persistent=False,
        )
        self.kernel = weight.shape[-2:]
        self.eval()

    def forward(self, value, cache_x=None):
        native = self.native
        original = native.native if self.causal else native
        if (
            not self.eligible
            or value.dtype != torch.float32
            or not value.is_cuda
            or self.packed.device != value.device
        ):
            return native(value, cache_x) if self.causal else native(value)
        if self.causal:
            if (
                cache_x is not None
                or value.shape[2] != 1
                or original._padding[4] != original.dilation[0] * (original.kernel_size[0] - 1)
            ):
                return native(value, cache_x)
            x = value[:, :, 0]
            stride, padding, dilation = (
                original.stride[1:],
                (original._padding[2], original._padding[0]),
                original.dilation[1:],
            )
        else:
            x = value
            stride, padding, dilation = original.stride, original.padding, original.dilation
        b, c, h, w = x.shape
        n = original.weight.shape[0]
        kh, kw = self.kernel
        sh, sw = stride
        ph, pw = padding
        dh, dw = dilation
        oh = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        ow = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        result = torch.empty(
            (b, n, oh, ow), device=x.device, dtype=torch.float32, memory_format=torch.channels_last
        )
        _conv[lambda meta: (triton.cdiv(b * oh * ow, meta["BM"]), triton.cdiv(n, meta["BN"]))](
            x,
            self.packed,
            original.bias if original.bias is not None else result,
            result,
            b,
            c,
            n,
            h,
            w,
            oh,
            ow,
            kh,
            kw,
            sh,
            sw,
            ph,
            pw,
            dh,
            dw,
            *x.stride(),
            original.bias is not None,
        )
        return result.unsqueeze(2) if self.causal else result


def install_fp32_convolutions(module):
    from oneflow_policy.infer.common.wan import ImageCausalConv

    for name, child in tuple(module._modules.items()):
        if isinstance(child, ImageCausalConv):
            module._modules[name] = HardwareConv2d(child, causal=True)
        elif isinstance(child, torch.nn.Conv2d):
            module._modules[name] = HardwareConv2d(child)
        elif child is not None:
            install_fp32_convolutions(child)
