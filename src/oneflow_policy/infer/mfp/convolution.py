"""Short-spatial NHWC convolution with deterministic split-K reduction."""

import torch
import triton
import triton.language as tl


@triton.jit
def _conv(
    X,
    W,
    P,
    M: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    IW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    SPLIT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    part = tl.program_id(2)
    k = part * BK + tl.arange(0, BK)
    b = m // (OH * OW)
    oh, ow = (m // OW) % OH, m % OW
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(triton.cdiv(C * R * S, BK * SPLIT)):
        ih = oh[:, None] * STRIDE - PAD + k[None, :] // (S * C)
        iw = ow[:, None] * STRIDE - PAD + (k[None, :] // C) % S
        x = tl.load(
            X + ((b[:, None] * H + ih) * IW + iw) * C + k[None, :] % C,
            (m[:, None] < M)
            & (k[None, :] < C * R * S)
            & (ih >= 0)
            & (ih < H)
            & (iw >= 0)
            & (iw < IW),
            other=0,
        )
        w = tl.load(
            W + n[None, :] * (C * R * S) + k[:, None],
            (n[None, :] < N) & (k[:, None] < C * R * S),
            other=0,
        )
        acc = tl.dot(x, w, acc)
        k += BK * SPLIT
    tl.store(
        P + part * M * N + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N)
    )


class Convolution(torch.nn.Module):
    def __init__(self, native, split=4):
        super().__init__()
        self.native, self.split = native, split

    def forward(self, x):
        layer = self.native
        b, c, h, w = x.shape
        n = layer.out_channels
        r, s = layer.kernel_size
        stride, pad = layer.stride[0], layer.padding[0]
        oh, ow = (h + 2 * pad - r) // stride + 1, (w + 2 * pad - s) // stride + 1
        if max(oh, ow) > 5 or layer.groups != 1 or layer.bias is not None:
            return layer(x)
        x = x.to(layer.weight.dtype).contiguous(memory_format=torch.channels_last)
        partial = torch.empty((self.split, b * oh * ow, n), device=x.device, dtype=torch.float32)
        _conv[(triton.cdiv(b * oh * ow, 16), triton.cdiv(n, 32), self.split)](
            x,
            layer.weight,
            partial,
            b * oh * ow,
            n,
            c,
            h,
            w,
            oh,
            ow,
            r,
            s,
            stride,
            pad,
            self.split,
            16,
            32,
            64,
            num_warps=4,
            num_stages=2,
        )
        return partial, (b, n, oh, ow), layer.weight.dtype


def install(native):
    for layer in native.key_model_map.values():
        for stage in (layer.layer3, layer.layer4):
            for block in stage:
                block.conv1 = Convolution(block.conv1)
                block.conv2 = Convolution(block.conv2)
