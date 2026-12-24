"""Fresh RGB resize kernels preserving Pillow's two uint8 rounding passes."""

import triton
import triton.language as tl


@triton.jit
def axis(
    X,
    INDICES,
    W,
    Y,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    TARGET: tl.constexpr,
    TAPS: tl.constexpr,
    HORIZONTAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    size = HEIGHT * TARGET * 3 if HORIZONTAL else TARGET * WIDTH * 3
    valid = offsets < size
    if HORIZONTAL:
        row = offsets // (TARGET * 3)
        position = offsets // 3 % TARGET
        column = offsets % 3
    else:
        position = offsets // (WIDTH * 3)
        column = offsets % (WIDTH * 3)
    value = tl.full((BLOCK,), 1 << 21, tl.int32)
    for tap in range(TAPS):
        index = tl.load(INDICES + position * TAPS + tap, valid, 0)
        weight = tl.load(W + position * TAPS + tap, valid, 0)
        address = row * WIDTH * 3 + index * 3 + column if HORIZONTAL else index * WIDTH * 3 + column
        pixel = tl.load(X + address, valid, 0).to(tl.int32)
        value += pixel * weight
    tl.store(Y + offsets, tl.minimum(tl.maximum(value >> 22, 0), 255), valid)


@triton.jit
def compose(H, L, R, Y, BF16: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < 3 * 384 * 320
    channel = offset // (384 * 320)
    row = offset // 320 % 384
    column = offset % 320
    head = tl.load(H + row * 320 * 3 + column * 3 + channel, valid & (row < 256), 0)
    left = tl.load(
        L + (row - 256) * 160 * 3 + column * 3 + channel, valid & (row >= 256) & (column < 160), 0
    )
    right = tl.load(
        R + (row - 256) * 160 * 3 + (column - 160) * 3 + channel,
        valid & (row >= 256) & (column >= 160),
        0,
    )
    pixel = tl.where(row < 256, head, tl.where(column < 160, left, right)).to(tl.float32)
    value = pixel * (2.0 / 255.0)
    if BF16:
        value = value.to(tl.bfloat16).to(tl.float32)
    tl.store(Y + offset, value - 1.0, valid)
