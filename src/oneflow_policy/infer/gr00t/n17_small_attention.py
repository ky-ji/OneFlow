"""Single-tile BF16 attention for the pinned single-robot warm DiT shapes.

Each head fits its complete key sequence in one tile. Softmax accumulates in
FP32; probability/value multiplication uses the native BF16 tensor cores.
This is an optional eval operator, with no parameter or activation quantization.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _small_attention(
    Q,
    K,
    V,
    Out,
    N: tl.constexpr,
    SCALE: tl.constexpr,
    QB: tl.constexpr,
    QH: tl.constexpr,
    QM: tl.constexpr,
    KB: tl.constexpr,
    KH: tl.constexpr,
    KN: tl.constexpr,
    VB: tl.constexpr,
    VH: tl.constexpr,
    VN: tl.constexpr,
    BN: tl.constexpr,
):
    bh = tl.program_id(0)
    batch, head = bh // 32, bh % 32
    m, n, d = tl.arange(0, 64), tl.arange(0, BN), tl.arange(0, 64)
    q = tl.load(
        Q + batch * QB + head * QH + m[:, None] * QM + d[None, :],
        (m[:, None] < 41) & (d[None, :] < 48),
        other=0,
    )
    k = tl.load(
        K + batch * KB + head * KH + n[None, :] * KN + d[:, None],
        (n[None, :] < N) & (d[:, None] < 48),
        other=0,
    )
    scores = tl.dot(q, k) * SCALE
    scores = tl.where(n[None, :] < N, scores, float("-inf"))
    probabilities = tl.exp(scores - tl.max(scores, 1)[:, None])
    probabilities = probabilities / tl.sum(probabilities, 1)[:, None]
    v = tl.load(
        V + batch * VB + head * VH + n[:, None] * VN + d[None, :],
        (n[:, None] < N) & (d[None, :] < 48),
        other=0,
    )
    result = tl.dot(probabilities.to(q.dtype), v)
    tl.store(
        Out + ((batch * 41 + m[:, None]) * 32 + head) * 48 + d[None, :],
        result,
        (m[:, None] < 41) & (d[None, :] < 48),
    )


def supported(query, key, value):
    return (
        tuple(query.shape) == (4, 32, 41, 48)
        and key.ndim == value.ndim == 4
        and tuple(key.shape) == tuple(value.shape)
        and key.shape[0] == 4
        and key.shape[1] == 32
        and key.shape[2] in (10, 41, 80)
        and key.shape[3] == 48
        and all(
            x.device == query.device
            and x.device.type == "cuda"
            and x.dtype == torch.bfloat16
            and x.stride(-1) == 1
            for x in (query, key, value)
        )
    )


@torch.library.custom_op("oneflow_n17::small_attention_head_merge", mutates_args=())
def small_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    if not supported(query, key, value):
        raise ValueError("Unsupported N1.7 small-attention shape or precision")
    # Match the following head merge. A BHMD-contiguous output would require an
    # extra transpose/copy before every attention output projection.
    output = torch.empty((4, 41, 32, 48), device=query.device, dtype=query.dtype).transpose(1, 2)
    _small_attention[(4 * 32,)](
        query,
        key,
        value,
        output,
        key.shape[2],
        scale,
        *query.stride()[:3],
        *key.stride()[:3],
        *value.stride()[:3],
        max(16, triton.next_power_of_2(key.shape[2])),
        num_warps=4,
    )
    return output


@small_attention.register_fake
def _fake(query, key, value, scale):
    return torch.empty((4, 41, 32, 48), device=query.device, dtype=query.dtype).transpose(1, 2)
