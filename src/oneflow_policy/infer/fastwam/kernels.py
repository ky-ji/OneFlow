"""Wan inference fusions, preserving BF16 boundaries and float64 rotary math."""

import torch
import triton
import triton.language as tl


@triton.jit
def _norm_mod(
    X,
    S,
    A,
    Y,
    K: tl.constexpr,
    SEQ: tl.constexpr,
    XB: tl.constexpr,
    XS: tl.constexpr,
    MB: tl.constexpr,
    MS: tl.constexpr,
    MSEQ: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    channel = tl.arange(0, BLOCK)
    valid = channel < K
    raw = tl.load(X + row // SEQ * XB + row % SEQ * XS + channel, valid, other=0)
    x = raw.to(tl.float32)
    mean = tl.sum(tl.where(valid, x, 0), 0) / K
    delta = x - mean
    variance = tl.sum(tl.where(valid, delta * delta, 0), 0) / K
    normalized = (delta * tl.rsqrt(variance + EPS)).to(raw.dtype).to(tl.float32)
    address = row // SEQ * MB + (row % SEQ if MSEQ > 1 else 0) * MS + channel
    shift = tl.load(S + address, valid, other=0).to(tl.float32)
    scale = tl.load(A + address, valid, other=0).to(tl.float32)
    multiplier = (scale + 1).to(raw.dtype).to(tl.float32)
    value = (normalized * multiplier).to(raw.dtype).to(tl.float32) + shift
    tl.store(Y + row * K + channel, value, valid)


def norm_mod(x, shift, scale, eps):
    if x.ndim != 3 or x.stride(-1) != 1 or shift.shape != scale.shape:
        raise ValueError("Wan modulation requires channel-contiguous rank-3 tensors")
    result = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    k, sequence = x.shape[-1], x.shape[1]
    _norm_mod[(x.numel() // k,)](
        x,
        shift,
        scale,
        result,
        k,
        sequence,
        x.stride(0),
        x.stride(1),
        shift.stride(0),
        shift.stride(1),
        shift.shape[1],
        float(eps),
        triton.next_power_of_2(k),
        enable_fp_fusion=False,
    )
    return result


@triton.jit
def _residual_norm(
    X,
    R,
    G,
    W,
    B,
    S,
    A,
    U,
    Y,
    K: tl.constexpr,
    SEQ: tl.constexpr,
    XB: tl.constexpr,
    XS: tl.constexpr,
    RB: tl.constexpr,
    RS: tl.constexpr,
    GB: tl.constexpr,
    GS: tl.constexpr,
    GSEQ: tl.constexpr,
    MB: tl.constexpr,
    MS: tl.constexpr,
    MSEQ: tl.constexpr,
    EPS: tl.constexpr,
    GATED: tl.constexpr,
    AFFINE: tl.constexpr,
    MODULATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    batch, token = row // SEQ, row % SEQ
    channel = tl.arange(0, BLOCK)
    valid = channel < K
    raw = tl.load(X + batch * XB + token * XS + channel, valid, other=0)
    residual = tl.load(R + batch * RB + token * RS + channel, valid, other=0).to(tl.float32)
    if GATED:
        gate = tl.load(
            G + batch * GB + (token if GSEQ > 1 else 0) * GS + channel, valid, other=0
        ).to(tl.float32)
        residual = (residual * gate).to(raw.dtype).to(tl.float32)
    updated = (raw.to(tl.float32) + residual).to(raw.dtype)
    tl.store(U + row * K + channel, updated, valid)
    value = updated.to(tl.float32)
    mean = tl.sum(tl.where(valid, value, 0), 0) / K
    delta = value - mean
    variance = tl.sum(tl.where(valid, delta * delta, 0), 0) / K
    normalized = delta * tl.rsqrt(variance + EPS)
    if AFFINE:
        weight = tl.load(W + channel, valid, other=0).to(tl.float32)
        bias = tl.load(B + channel, valid, other=0).to(tl.float32)
        normalized = normalized * weight + bias
    if MODULATE:
        normalized = normalized.to(raw.dtype).to(tl.float32)
        address = batch * MB + (token if MSEQ > 1 else 0) * MS + channel
        shift = tl.load(S + address, valid, other=0).to(tl.float32)
        scale = tl.load(A + address, valid, other=0).to(tl.float32)
        multiplier = (scale + 1).to(raw.dtype).to(tl.float32)
        normalized = (normalized * multiplier).to(raw.dtype).to(tl.float32) + shift
    tl.store(Y + row * K + channel, normalized, valid)


def residual_norm(x, residual, norm, *, gate=None, shift=None, scale=None):
    """Keep native residual rounding while fusing the following LayerNorm."""
    if x.ndim != 3 or x.shape != residual.shape or x.stride(-1) != 1:
        raise ValueError("Wan residual normalization requires matching rank-3 tensors")
    if residual.stride(-1) != 1 or (shift is None) != (scale is None):
        raise ValueError("Wan residual/modulation layout is unsupported")
    affine = norm.weight is not None
    if affine and norm.bias is None:
        raise ValueError("Native affine Wan LayerNorm requires its bias")
    updated, normalized = torch.empty_like(x), torch.empty_like(x)
    k, sequence = x.shape[-1], x.shape[1]
    _residual_norm[(x.numel() // k,)](
        x,
        residual,
        x if gate is None else gate,
        x if not affine else norm.weight,
        x if not affine else norm.bias,
        x if shift is None else shift,
        x if scale is None else scale,
        updated,
        normalized,
        k,
        sequence,
        x.stride(0),
        x.stride(1),
        residual.stride(0),
        residual.stride(1),
        0 if gate is None else gate.stride(0),
        0 if gate is None else gate.stride(1),
        1 if gate is None else gate.shape[1],
        0 if shift is None else shift.stride(0),
        0 if shift is None else shift.stride(1),
        1 if shift is None else shift.shape[1],
        float(norm.eps),
        gate is not None,
        affine,
        shift is not None,
        triton.next_power_of_2(k),
        enable_fp_fusion=False,
    )
    return updated, normalized


@triton.jit
def _gate_residual(
    X,
    R,
    G,
    Y,
    K: tl.constexpr,
    SEQ: tl.constexpr,
    XB: tl.constexpr,
    XS: tl.constexpr,
    RB: tl.constexpr,
    RS: tl.constexpr,
    GB: tl.constexpr,
    GS: tl.constexpr,
    GSEQ: tl.constexpr,
    SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, channel = offset // K, offset % K
    batch, token = row // SEQ, row % SEQ
    valid = offset < SIZE
    raw = tl.load(X + batch * XB + token * XS + channel, valid, other=0)
    residual = tl.load(R + batch * RB + token * RS + channel, valid, other=0).to(tl.float32)
    gate = tl.load(G + batch * GB + (token if GSEQ > 1 else 0) * GS + channel, valid, other=0).to(
        tl.float32
    )
    product = (residual * gate).to(raw.dtype).to(tl.float32)
    tl.store(Y + offset, raw.to(tl.float32) + product, valid)


def gate_residual(x, residual, gate):
    result = torch.empty_like(x)
    _gate_residual[(triton.cdiv(x.numel(), 1024),)](
        x,
        residual,
        gate,
        result,
        x.shape[-1],
        x.shape[1],
        x.stride(0),
        x.stride(1),
        residual.stride(0),
        residual.stride(1),
        gate.stride(0),
        gate.stride(1),
        gate.shape[1],
        x.numel(),
        1024,
        enable_fp_fusion=False,
    )
    return result


@triton.jit
def _gate_norm_mod(
    X,
    R,
    G,
    S,
    A,
    U,
    Y,
    K: tl.constexpr,
    SEQ: tl.constexpr,
    XB: tl.constexpr,
    XS: tl.constexpr,
    RB: tl.constexpr,
    RS: tl.constexpr,
    GB: tl.constexpr,
    GS: tl.constexpr,
    GSEQ: tl.constexpr,
    MB: tl.constexpr,
    MS: tl.constexpr,
    MSEQ: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    channel = tl.arange(0, BLOCK)
    valid = channel < K
    batch, token = row // SEQ, row % SEQ
    raw = tl.load(X + batch * XB + token * XS + channel, valid, other=0)
    residual = tl.load(R + batch * RB + token * RS + channel, valid, other=0).to(tl.float32)
    gate = tl.load(G + batch * GB + (token if GSEQ > 1 else 0) * GS + channel, valid, other=0).to(
        tl.float32
    )
    product = (residual * gate).to(raw.dtype).to(tl.float32)
    # Match the separate gate kernel's BF16 store before the following norm reads it.
    updated = (raw.to(tl.float32) + product).to(raw.dtype)
    tl.store(U + row * K + channel, updated, valid)
    x = updated.to(tl.float32)
    mean = tl.sum(tl.where(valid, x, 0), 0) / K
    delta = x - mean
    variance = tl.sum(tl.where(valid, delta * delta, 0), 0) / K
    normalized = (delta * tl.rsqrt(variance + EPS)).to(raw.dtype).to(tl.float32)
    address = batch * MB + (token if MSEQ > 1 else 0) * MS + channel
    shift = tl.load(S + address, valid, other=0).to(tl.float32)
    scale = tl.load(A + address, valid, other=0).to(tl.float32)
    multiplier = (scale + 1).to(raw.dtype).to(tl.float32)
    value = (normalized * multiplier).to(raw.dtype).to(tl.float32) + shift
    tl.store(Y + row * K + channel, value, valid)


def gate_norm_mod(x, residual, gate, shift, scale, eps):
    """Write the fresh gated residual and following norm, retaining both casts."""
    if x.ndim != 3 or x.stride(-1) != 1 or shift.shape != scale.shape:
        raise ValueError("Wan modulation requires channel-contiguous rank-3 tensors")
    updated = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    normalized = torch.empty_like(updated)
    _gate_norm_mod[(x.numel() // x.shape[-1],)](
        x,
        residual,
        gate,
        shift,
        scale,
        updated,
        normalized,
        x.shape[-1],
        x.shape[1],
        x.stride(0),
        x.stride(1),
        residual.stride(0),
        residual.stride(1),
        gate.stride(0),
        gate.stride(1),
        gate.shape[1],
        shift.stride(0),
        shift.stride(1),
        shift.shape[1],
        float(eps),
        triton.next_power_of_2(x.shape[-1]),
        enable_fp_fusion=False,
    )
    return updated, normalized


@triton.jit
def _rms_rope(
    X,
    W,
    F,
    Y,
    K: tl.constexpr,
    SEQ: tl.constexpr,
    HEAD: tl.constexpr,
    XB: tl.constexpr,
    XS: tl.constexpr,
    FS: tl.constexpr,
    FD: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    REUSE_PARTNER: tl.constexpr = False,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    valid = offsets < K
    base = row // SEQ * XB + row % SEQ * XS
    raw = tl.load(X + base + offsets, valid, other=0)
    value = raw.to(tl.float32)
    inv = tl.rsqrt(tl.sum(tl.where(valid, value * value, 0), 0) / K + EPS)
    weight = tl.load(W + offsets, valid, other=0).to(tl.float32)
    scaled = ((value * inv).to(raw.dtype).to(tl.float32) * weight).to(raw.dtype).to(tl.float64)
    if REUSE_PARTNER:
        even, odd = tl.split(tl.reshape(scaled, (BLOCK // 2, 2)))
        other = tl.reshape(tl.join(odd, even), (BLOCK,))
    else:
        paired = offsets ^ 1
        other = tl.load(X + base + paired, valid, other=0).to(tl.float32)
        weight_other = tl.load(W + paired, valid, other=0).to(tl.float32)
        other = (
            ((other * inv).to(raw.dtype).to(tl.float32) * weight_other).to(raw.dtype).to(tl.float64)
        )
    frequency = row % SEQ * FS + (offsets % HEAD // 2) * FD
    cosine = tl.load(F + frequency, valid, other=0).to(tl.float64)
    sine = tl.load(F + frequency + 1, valid, other=0).to(tl.float64)
    rotated = tl.where(
        offsets % 2 == 0, scaled * cosine - other * sine, other * sine + scaled * cosine
    )
    tl.store(Y + row * K + offsets, rotated, valid)


def rms_rope(x, weight, eps, frequencies, heads):
    if frequencies.dtype != torch.complex128 or x.stride(-1) != 1:
        raise ValueError("Native Wan rotary frequencies must retain complex128 precision")
    frequency = torch.view_as_real(frequencies).reshape(x.shape[1], -1, 2)
    result = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    k, sequence = x.shape[-1], x.shape[1]
    _rms_rope[(x.numel() // k,)](
        x,
        weight,
        frequency,
        result,
        k,
        sequence,
        k // heads,
        x.stride(0),
        x.stride(1),
        frequency.stride(0),
        frequency.stride(1),
        float(eps),
        triton.next_power_of_2(k),
        enable_fp_fusion=False,
    )
    return result


@triton.jit
def _paired_rms_rope(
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
    REUSE_PARTNER: tl.constexpr = False,
):
    # Each CTA executes the existing arithmetic for one Q or K row. Joining
    # their launch preserves BF16 cast boundaries and FP64 rotary arithmetic.
    if tl.program_id(1) == 0:
        _rms_rope(Q, WQ, F, YQ, WIDTH, SEQ, HEAD, QB, QS, FS, FD, EPSQ, BLOCK, REUSE_PARTNER)
    else:
        _rms_rope(K, WK, F, YK, WIDTH, SEQ, HEAD, KB, KS, FS, FD, EPSK, BLOCK, REUSE_PARTNER)


def paired_rms_rope(
    q, k, q_weight, k_weight, q_eps, k_eps, frequencies, heads, *, reuse_partner=False
):
    if (
        q.shape != k.shape
        or q.ndim != 3
        or q.dtype != k.dtype
        or q.device != k.device
        or frequencies.dtype != torch.complex128
        or q.stride(-1) != 1
        or k.stride(-1) != 1
    ):
        raise ValueError("Paired Wan rotary needs matching Q/K and native complex128 frequencies")
    frequency = torch.view_as_real(frequencies).reshape(q.shape[1], -1, 2)
    outputs = tuple(torch.empty(q.shape, dtype=q.dtype, device=q.device) for _ in range(2))
    width, sequence = q.shape[-1], q.shape[1]
    _paired_rms_rope[(q.numel() // width, 2)](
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
        reuse_partner,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return outputs


@triton.jit
def _image_norm_silu(
    X,
    G,
    B,
    Y,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    XB: tl.constexpr,
    XC: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
    YB: tl.constexpr,
    YC: tl.constexpr,
    YH: tl.constexpr,
    YW: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pixels = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    channels = tl.arange(0, BLOCK_C)
    batch = tl.program_id(1)
    valid = (pixels[:, None] < H * W) & (channels[None, :] < C)
    address = (
        batch * XB + pixels[:, None] // W * XH + pixels[:, None] % W * XW + channels[None, :] * XC
    )
    raw = tl.load(X + address, valid, other=0)
    x = raw.to(tl.float32)
    norm = tl.sqrt(tl.sum(x * x, 1)).to(raw.dtype).to(tl.float32)
    minimum = tl.full((), 1e-12, tl.float32).to(raw.dtype).to(tl.float32)
    norm = tl.maximum(norm, minimum)
    value = (x / norm[:, None]).to(raw.dtype).to(tl.float32)
    value = (value * SCALE).to(raw.dtype).to(tl.float32)
    gamma = tl.load(G + channels, channels < C, other=0).to(tl.float32)
    value = (value * gamma[None, :]).to(raw.dtype).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(B + channels, channels < C, other=0).to(tl.float32)
        value = (value + bias[None, :]).to(raw.dtype).to(tl.float32)
    output = value / (1 + tl.exp(-value))
    address_y = (
        batch * YB + pixels[:, None] // W * YH + pixels[:, None] % W * YW + channels[None, :] * YC
    )
    tl.store(Y + address_y, output, valid)


def image_norm_silu(x, gamma, bias, scale):
    if x.ndim != 5 or x.shape[2] != 1:
        raise ValueError("Image VAE fusion requires a single-frame BCHTW tensor")
    result = torch.empty_like(x)
    c, h, w = x.shape[1], x.shape[-2], x.shape[-1]
    _image_norm_silu[(triton.cdiv(h * w, 16), x.shape[0])](
        x,
        gamma,
        gamma if bias is None else bias,
        result,
        c,
        h,
        w,
        x.stride(0),
        x.stride(1),
        x.stride(-2),
        x.stride(-1),
        result.stride(0),
        result.stride(1),
        result.stride(-2),
        result.stride(-1),
        float(scale),
        bias is not None,
        triton.next_power_of_2(c),
        16,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return result


@triton.jit
def _group_rms(
    X,
    W,
    Y,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    XB: tl.constexpr,
    XG: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    channel = tl.arange(0, BLOCK)
    valid = channel < K
    raw = tl.load(X + row // GROUPS * XB + row % GROUPS * XG + channel, valid, other=0)
    value = raw.to(tl.float32)
    variance = tl.sum(tl.where(valid, value * value, 0), 0) / K
    normalized = (value * tl.rsqrt(variance + EPS)).to(raw.dtype).to(tl.float32)
    weight = tl.load(W + row % GROUPS * K + channel, valid, other=0).to(tl.float32)
    tl.store(Y + row * K + channel, normalized * weight, valid)


def grouped_rms(x, weights, eps):
    result = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    k, groups = x.shape[-1], x.shape[1]
    _group_rms[(x.numel() // k,)](
        x,
        weights,
        result,
        k,
        groups,
        x.stride(0),
        x.stride(1),
        float(eps),
        triton.next_power_of_2(k),
        enable_fp_fusion=False,
    )
    return result


@triton.jit
def _prefix_attention(
    Q,
    PK,
    PV,
    AK,
    AV,
    LC,
    Y,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    LQ: tl.constexpr,
    LP: tl.constexpr,
    LA: tl.constexpr,
    WEIGHTED: tl.constexpr,
    QB: tl.constexpr,
    QS: tl.constexpr,
    PKS: tl.constexpr,
    PVS: tl.constexpr,
    AKB: tl.constexpr,
    AKS: tl.constexpr,
    AVB: tl.constexpr,
    AVS: tl.constexpr,
    BD: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr = 32,
):
    batch_head = tl.program_id(0)
    batch, head = batch_head // HEADS, batch_head % HEADS
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    columns = tl.arange(0, BD)
    q = tl.load(
        Q + batch * QB + rows[:, None] * QS + head * D + columns[None, :],
        (rows[:, None] < LQ) & (columns[None, :] < D),
        other=0,
    )
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    total = tl.zeros((BM,), tl.float32)
    accumulator = tl.zeros((BM, BD), tl.float32)
    # Online softmax follows the FlashAttention recurrence described in the
    # official Triton fused-attention tutorial. This loader reads a B=1 visual
    # prefix and this stage's action K/V directly, without concatenating them.
    for start in range(0, tl.cdiv(LP + LA, BN)):
        positions = start * BN + tl.arange(0, BN)
        prefix = positions < LP
        suffix = (positions >= LP) & (positions < LP + LA)
        pk = tl.load(
            PK + positions[:, None] * PKS + head * D + columns[None, :],
            prefix[:, None] & (columns[None, :] < D),
            other=0,
        )
        ak = tl.load(
            AK + batch * AKB + (positions[:, None] - LP) * AKS + head * D + columns[None, :],
            suffix[:, None] & (columns[None, :] < D),
            other=0,
        )
        keys = tl.where(prefix[:, None], pk, ak)
        scores = tl.dot(q, tl.trans(keys)) * (1.4426950408889634 * D**-0.5)
        if WEIGHTED:
            log_counts = tl.load(LC + positions, prefix, other=0)
            scores += log_counts[None, :] * 1.4426950408889634
        scores = tl.where(positions[None, :] < LP + LA, scores, -float("inf"))
        next_maximum = tl.maximum(maximum, tl.max(scores, 1))
        correction = tl.exp2(maximum - next_maximum)
        probability = tl.exp2(scores - next_maximum[:, None])
        pv = tl.load(
            PV + positions[:, None] * PVS + head * D + columns[None, :],
            prefix[:, None] & (columns[None, :] < D),
            other=0,
        )
        av = tl.load(
            AV + batch * AVB + (positions[:, None] - LP) * AVS + head * D + columns[None, :],
            suffix[:, None] & (columns[None, :] < D),
            other=0,
        )
        values = tl.where(prefix[:, None], pv, av)
        accumulator = tl.dot(
            probability.to(values.dtype), values, accumulator * correction[:, None]
        )
        total = total * correction + tl.sum(probability, 1)
        maximum = next_maximum
    result = accumulator / total[:, None]
    tl.store(
        Y + batch * LQ * HEADS * D + rows[:, None] * HEADS * D + head * D + columns[None, :],
        result,
        (rows[:, None] < LQ) & (columns[None, :] < D),
    )


def prefix_attention(q, prefix_k, prefix_v, action_k, action_v, heads, *, key_tile=64):
    if q.ndim != 3 or q.shape[1] != 32 or action_k.shape != q.shape or action_v.shape != q.shape:
        raise ValueError("Visual prefix attention requires H32 action stages")
    return shared_prefix_attention(
        q, prefix_k, prefix_v, action_k, action_v, heads, key_tile=key_tile
    )


def shared_prefix_attention(
    q, prefix_k, prefix_v, suffix_k, suffix_v, heads, log_counts=None, *, key_tile=64
):
    tensors = (q, prefix_k, prefix_v, suffix_k, suffix_v)
    if (
        q.ndim != 3
        or q.shape[-1] % heads
        or any(x.dtype != torch.bfloat16 or not x.is_cuda or x.stride(-1) != 1 for x in tensors)
        or prefix_k.shape != prefix_v.shape
        or prefix_k.shape[0] != 1
        or prefix_k.shape[-1] != q.shape[-1]
        or suffix_k.shape != suffix_v.shape
        or suffix_k.shape[0] != len(q)
        or suffix_k.shape[-1] != q.shape[-1]
    ):
        raise ValueError("Prefix attention requires dense BF16 queries and one shared prefix")
    d = q.shape[-1] // heads
    # The measured H32 / 120-token visual prefix fits in one key tile on SM80.
    # Other geometry and weighted text attention retain their existing plan.
    wide = (
        key_tile == 256
        and len(q) > 1
        and q.shape[1] == 32
        and prefix_k.shape[1] == 120
        and suffix_k.shape[1] == 32
        and heads == 24
        and d == 128
        and log_counts is None
    )
    result = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    _prefix_attention[(len(q) * heads, triton.cdiv(q.shape[1], 32))](
        q,
        prefix_k,
        prefix_v,
        suffix_k,
        suffix_v,
        q if log_counts is None else log_counts,
        result,
        heads,
        d,
        q.shape[1],
        prefix_k.shape[1],
        suffix_k.shape[1],
        log_counts is not None,
        q.stride(0),
        q.stride(1),
        prefix_k.stride(1),
        prefix_v.stride(1),
        suffix_k.stride(0),
        suffix_k.stride(1),
        suffix_v.stride(0),
        suffix_v.stride(1),
        max(16, triton.next_power_of_2(d)),
        256 if wide else 64,
        num_warps=4,
        num_stages=1 if wide else 2,
    )
    return result


@triton.jit
def _image_attention_scores(
    Q,
    K,
    S,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    BM: tl.constexpr = 32,
    BN: tl.constexpr = 64,
    BK: tl.constexpr = 64,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, 640, BK):
        q = tl.load(Q + m[:, None] * SQ + (k[None, :] + start), m[:, None] < 480, 0)
        v = tl.load(K + n[None, :] * SK + (k[:, None] + start), n[None, :] < 480, 0)
        acc = tl.dot(q, v, acc)
    tl.store(
        S + m[:, None] * 480 + n[None, :],
        acc * (640.0**-0.5),
        (m[:, None] < 480) & (n[None, :] < 480),
    )


@triton.jit
def _image_attention_exponentials(S, P, L):
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    x = tl.load(S + row * 480 + col, col < 480, float("-inf")) * 1.4426950408889634
    value = tl.exp2(x - tl.max(x, 0))
    den = tl.sum(value, 0)
    tl.store(P + row * 480 + col, value, col < 480)
    tl.store(L + row, den)


@triton.jit
def _image_attention_values(
    P,
    V,
    L,
    Y,
    SV: tl.constexpr,
    BM: tl.constexpr = 32,
    BN: tl.constexpr = 64,
    BK: tl.constexpr = 64,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, 480, BK):
        kk = k + start
        p = tl.load(P + m[:, None] * 480 + kk[None, :], (m[:, None] < 480) & (kk[None, :] < 480), 0)
        v = tl.load(V + kk[:, None] * SV + n[None, :], kk[:, None] < 480, 0)
        acc = tl.dot(p, v, acc)
    den = tl.load(L + m, m < 480, 1)
    tl.store(Y + m[:, None] * 640 + n[None, :], acc / den[:, None], m[:, None] < 480)


def image_attention(q, k, v):
    """Actual VAE geometry: full-row softmax, BF16 exponentials, FP32 sums."""
    assert q.shape == k.shape == v.shape == (1, 1, 480, 640)
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16
    assert q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
    scores = torch.empty((480, 480), dtype=torch.float32, device=q.device)
    probability = torch.empty((480, 480), dtype=torch.bfloat16, device=q.device)
    denominator = torch.empty((480,), dtype=torch.float32, device=q.device)
    out = torch.empty_strided(
        (1, 1, 480, 640), (307200, 640, 640, 1), dtype=q.dtype, device=q.device
    )
    _image_attention_scores[(15, 8)](
        q, k, scores, q.stride(-2), k.stride(-2), num_warps=4, num_stages=3, enable_fp_fusion=False
    )
    _image_attention_exponentials[(480,)](
        scores, probability, denominator, num_warps=4, enable_fp_fusion=False
    )
    _image_attention_values[(15, 10)](
        probability,
        v,
        denominator,
        out,
        v.stride(-2),
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False,
    )
    return out
