"""BF16 AdaLN fusion for N1.7, retaining native intermediate rounding.

Row reduction follows the Triton layer-normalization tutorial. Unlike a generic
FP32 fused expression, each original BF16 cast remains explicit here.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _adaln(
    X,
    Scale,
    Shift,
    Y,
    WIDTH: tl.constexpr,
    TOKENS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    values = tl.load(X + row * WIDTH + columns, columns < WIDTH, 0).to(tl.float32)
    mean = tl.sum(values, 0) / WIDTH
    centered = tl.where(columns < WIDTH, values - mean, 0)
    variance = tl.sum(centered * centered, 0) / WIDTH
    normalized = (centered * tl.rsqrt(variance + EPS)).to(Y.dtype.element_ty).to(tl.float32)
    scale = tl.load(Scale + (row // TOKENS) * WIDTH + columns, columns < WIDTH, 0).to(tl.float32)
    shift = tl.load(Shift + (row // TOKENS) * WIDTH + columns, columns < WIDTH, 0).to(tl.float32)
    factor = (1.0 + scale).to(Y.dtype.element_ty).to(tl.float32)
    multiplied = (normalized * factor).to(Y.dtype.element_ty).to(tl.float32)
    tl.store(Y + row * WIDTH + columns, multiplied + shift, columns < WIDTH)


def adaln(value, scale, shift, eps):
    if not value.is_contiguous() or value.dtype != torch.bfloat16:
        return (
            torch.nn.functional.layer_norm(value, (value.shape[-1],), eps=eps)
            * (1 + scale[:, None])
            + shift[:, None]
        )
    output = torch.empty_like(value)
    width = value.shape[-1]
    _adaln[(value.numel() // width,)](
        value,
        scale.contiguous(),
        shift.contiguous(),
        output,
        width,
        value.shape[1],
        eps,
        triton.next_power_of_2(width),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output
