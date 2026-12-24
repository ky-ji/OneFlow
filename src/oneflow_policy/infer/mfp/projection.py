"""Small-row visual projections, with explicit native autocast rounding."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gemv(
    X,
    W,
    B,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    LEAKY: tl.constexpr,
    SLOPE: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    # Cast input exactly as native autocast Linear, then accumulate in FP32.
    w = tl.load(
        W + cols[:, None] * K + ks[None, :], (cols[:, None] < N) & (ks[None, :] < K), other=0
    )
    x = tl.load(X + row * K + ks, ks < K, other=0).to(w.dtype).to(tl.float32)
    v = tl.sum(w.to(tl.float32) * x[None, :], axis=1)
    v += tl.load(B + cols, cols < N, other=0).to(tl.float32)
    v = v.to(w.dtype).to(tl.float32)
    if LEAKY:
        v = tl.where(v > 0.0, v, SLOPE * v)
    tl.store(Y + row * N + cols, v, cols < N)


class VisualProjection(torch.nn.Module):
    def __init__(self, native):
        super().__init__()
        if not (
            len(native) == 3
            and isinstance(native[0], torch.nn.Linear)
            and isinstance(native[1], torch.nn.LeakyReLU)
            and isinstance(native[2], torch.nn.Linear)
        ):
            raise ValueError("Visual projection requires Linear/LeakyReLU/Linear")
        self.native = native

    def forward(self, value):
        for layer, leaky in ((self.native[0], True), (self.native[2], False)):
            m, k = value.shape
            n = layer.weight.shape[0]
            out = torch.empty((m, n), device=value.device, dtype=layer.weight.dtype)
            _gemv[(m, triton.cdiv(n, 4))](
                value,
                layer.weight,
                layer.bias,
                out,
                n,
                k,
                leaky,
                self.native[1].negative_slope,
                triton.next_power_of_2(k),
                4,
                num_warps=4,
                enable_fp_fusion=False,
            )
            value = out
        return value
