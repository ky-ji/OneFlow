"""Inference kernels for the actual MFP/Wan channel dimensions and cast order."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _norm_gelu_kernel(
    X,
    W,
    B,
    Y,
    K: tl.constexpr,
    SEQ: tl.constexpr,
    STRIDE_B: tl.constexpr,
    STRIDE_S: tl.constexpr,
    EPS: tl.constexpr,
    RMS: tl.constexpr,
    GELU: tl.constexpr,
    HAS_W: tl.constexpr,
    HAS_B: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    valid = offsets < K
    address = (row // SEQ) * STRIDE_B + (row % SEQ) * STRIDE_S + offsets
    raw = tl.load(X + address, valid, other=0)
    value = raw.to(tl.float32)
    if GELU == 1:  # MFP's GELU -> LayerNorm after the 4x expansion GEMM.
        value = (
            (0.5 * value * (1.0 + libdevice.erf(value * 0.7071067811865476)))
            .to(raw.dtype)
            .to(tl.float32)
        )
    if RMS:
        variance = tl.sum(tl.where(valid, value * value, 0), axis=0) / K
        normalized = value * tl.rsqrt(variance + EPS)
        # Wan RMSNorm rounds to the input dtype before multiplying its weight.
        normalized = normalized.to(raw.dtype).to(tl.float32)
    else:
        mean = tl.sum(tl.where(valid, value, 0), axis=0) / K
        centered = value - mean
        variance = tl.sum(tl.where(valid, centered * centered, 0), axis=0) / K
        normalized = centered * tl.rsqrt(variance + EPS)
    if HAS_W:
        normalized = normalized * tl.load(W + offsets, valid, other=0).to(tl.float32)
    if HAS_B:
        normalized = normalized + tl.load(B + offsets, valid, other=0).to(tl.float32)
    normalized = normalized.to(raw.dtype).to(tl.float32)
    if GELU == 2:  # MFP's input LayerNorm -> exact GELU.
        normalized = 0.5 * normalized * (1.0 + libdevice.erf(normalized * 0.7071067811865476))
    tl.store(Y + row * K + offsets, normalized, valid)


def norm_gelu(x, weight, bias, eps, *, rms=False, gelu=0):
    import torch

    if not x.is_cuda or x.ndim not in (2, 3) or x.stride(-1) != 1:
        raise ValueError("Fused normalization needs CUDA rank-2/3 channel-contiguous input")
    if x.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Kernels preserve the selected FP32/BF16 model profiles")
    k = x.shape[-1]
    if not 1 <= k <= 8192:
        raise ValueError("Unsupported normalization width")
    sequence = x.shape[1] if x.ndim == 3 else 1
    rows = x.numel() // k
    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _norm_gelu_kernel[(rows,)](
        x,
        x if weight is None else weight,
        x if bias is None else bias,
        output,
        k,
        sequence,
        x.stride(0),
        x.stride(1) if x.ndim == 3 else 0,
        float(eps),
        rms,
        gelu,
        weight is not None,
        bias is not None,
        triton.next_power_of_2(k),
        num_warps=4 if k <= 4096 else 8,
        enable_fp_fusion=False,
    )
    return output
