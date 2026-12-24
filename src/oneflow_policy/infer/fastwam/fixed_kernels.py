"""Accepted WAM operator kernels, independent of diagnostic search/launch code."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _action_up_gelu(
    X,
    W,
    B,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    reduction = tl.arange(0, BK)
    accumulator = tl.full((BM, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        index = start * BK + reduction
        x = tl.load(
            X + rows[:, None] * K + index[None, :],
            (rows[:, None] < M) & (index[None, :] < K),
            other=0,
        )
        w = tl.load(
            W + index[:, None] * N + columns[None, :],
            (index[:, None] < K) & (columns[None, :] < N),
            other=0,
        )
        accumulator = tl.dot(x, w, accumulator)
    bias = tl.load(B + columns, columns < N, other=0).to(tl.float32)
    value = (accumulator + bias[None, :]).to(tl.bfloat16).to(tl.float32)
    cubic = value * value * value
    scaled = 0.7978845608028654 * (value + 0.044715 * cubic)
    activated = 0.5 * value * (1.0 + libdevice.tanh(scaled))
    tl.store(
        Y + rows[:, None] * N + columns[None, :],
        activated,
        (rows[:, None] < M) & (columns[None, :] < N),
    )


@triton.jit
def _small_m_projection(
    X,
    W,
    B,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    reduction = tl.arange(0, BK)
    accumulator = tl.full((BM, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        index = start * BK + reduction
        x = tl.load(
            X + rows[:, None] * K + index[None, :],
            (rows[:, None] < M) & (index[None, :] < K),
            other=0,
        )
        w = tl.load(
            W + index[:, None] * N + columns[None, :],
            (index[:, None] < K) & (columns[None, :] < N),
            other=0,
        )
        accumulator = tl.dot(x, w, accumulator)
    if BIAS:
        bias = tl.load(B + columns, columns < N, other=0).to(tl.float32)
        accumulator += bias[None, :]
    tl.store(
        Y + rows[:, None] * N + columns[None, :],
        accumulator,
        (rows[:, None] < M) & (columns[None, :] < N),
    )


@triton.jit
def _rms_fp32_rotary(
    X,
    W,
    F,
    Y,
    WIDTH: tl.constexpr,
    SEQ: tl.constexpr,
    HEAD: tl.constexpr,
    XB: tl.constexpr,
    XS: tl.constexpr,
    FS: tl.constexpr,
    FD: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    valid = offsets < WIDTH
    base_offset = row // SEQ * XB + row % SEQ * XS
    raw = tl.load(X + base_offset + offsets, valid, other=0)
    value = raw.to(tl.float32)
    inv = tl.rsqrt(tl.sum(tl.where(valid, value * value, 0), 0) / WIDTH + EPS)
    weight = tl.load(W + offsets, valid, other=0).to(tl.float32)
    scaled = ((value * inv).to(raw.dtype).to(tl.float32) * weight).to(raw.dtype).to(tl.float32)
    paired = offsets ^ 1
    other = tl.load(X + base_offset + paired, valid, other=0).to(tl.float32)
    other_weight = tl.load(W + paired, valid, other=0).to(tl.float32)
    other = ((other * inv).to(raw.dtype).to(tl.float32) * other_weight).to(raw.dtype).to(tl.float32)
    frequency = row % SEQ * FS + (offsets % HEAD // 2) * FD
    cosine = tl.load(F + frequency, valid, other=0).to(tl.float32)
    sine = tl.load(F + frequency + 1, valid, other=0).to(tl.float32)
    # Only the rotation changes precision/FMA. Global FP fusion remains off,
    # retaining the original RMS reduction and both BF16 cast boundaries.
    signed_other = tl.where(offsets % 2 == 0, -other, other)
    rotated = tl.fma(scaled, cosine, signed_other * sine)
    tl.store(Y + row * WIDTH + offsets, rotated, valid)


@triton.jit
def _paired_rms_fp32_rotary(
    Q,
    K,
    WQ,
    WK,
    F,
    YQ,
    YK,
    WIDTH: tl.constexpr,
    SEQ: tl.constexpr,
    HEAD: tl.constexpr,
    QB: tl.constexpr,
    QS: tl.constexpr,
    KB: tl.constexpr,
    KS: tl.constexpr,
    FS: tl.constexpr,
    FD: tl.constexpr,
    EPSQ: tl.constexpr,
    EPSK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if tl.program_id(1) == 0:
        _rms_fp32_rotary(Q, WQ, F, YQ, WIDTH, SEQ, HEAD, QB, QS, FS, FD, EPSQ, BLOCK)
    else:
        _rms_fp32_rotary(K, WK, F, YK, WIDTH, SEQ, HEAD, KB, KS, FS, FD, EPSK, BLOCK)


def rotary(q, k, q_weight, k_weight, q_eps, k_eps, frequencies, heads):
    assert frequencies.dtype == torch.complex128
    frequency = torch.view_as_real(frequencies).reshape(q.shape[1], -1, 2)
    outputs = tuple(torch.empty(q.shape, dtype=q.dtype, device=q.device) for _ in range(2))
    width, sequence = q.shape[-1], q.shape[1]
    _paired_rms_fp32_rotary[(q.numel() // width, 2)](
        q,
        k,
        q_weight,
        k_weight,
        frequency,
        *outputs,
        width,
        sequence,
        width // heads,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        frequency.stride(0),
        frequency.stride(1),
        float(q_eps),
        float(k_eps),
        triton.next_power_of_2(width),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return outputs


def attention(q, pk, pv, ak, av, heads, counts, bm, bn, warps, flatten):
    from oneflow_policy.infer.fastwam.kernels import _prefix_attention

    shape = q.shape
    if flatten:
        # Every action-stage query uses the same text and fresh state K/V.
        # Only zero-stride expanded suffixes qualify; self attention never does.
        assert q.is_contiguous() and ak.stride(0) == av.stride(0) == 0
        q, ak, av = q.view(1, -1, shape[-1]), ak[:1], av[:1]
    d = q.shape[-1] // heads
    result = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    _prefix_attention[(len(q) * heads, triton.cdiv(q.shape[1], bm))](
        q,
        pk,
        pv,
        ak,
        av,
        q if counts is None else counts,
        result,
        heads,
        d,
        q.shape[1],
        pk.shape[1],
        ak.shape[1],
        counts is not None,
        q.stride(0),
        q.stride(1),
        pk.stride(1),
        pv.stride(1),
        ak.stride(0),
        ak.stride(1),
        av.stride(0),
        av.stride(1),
        max(16, triton.next_power_of_2(d)),
        bn,
        bm,
        num_warps=warps,
        num_stages=1,
    )
    return result.view(shape)
