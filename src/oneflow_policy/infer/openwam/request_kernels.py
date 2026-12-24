"""One exact finite predicate for up to three contiguous CUDA tensors."""

import torch
import triton
import triton.language as tl


@triton.jit
def _finite_flags(
    X, Y, Z, F, NX: tl.constexpr, NY: tl.constexpr, NZ: tl.constexpr, BLOCK: tl.constexpr
):
    p = tl.program_id(0)
    i = p * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < NX, other=0)
    y = tl.load(Y + i, i < NY, other=0)
    z = tl.load(Z + i, i < NZ, other=0)
    valid = (
        (x == x)
        & (tl.abs(x) != float("inf"))
        & (y == y)
        & (tl.abs(y) != float("inf"))
        & (z == z)
        & (tl.abs(z) != float("inf"))
    )
    tl.store(F + p, tl.min(valid.to(tl.int32), 0))


def finite_flags(tensors):
    arrays, sizes = list(tensors), [x.numel() for x in tensors]
    while len(arrays) < 3:
        arrays.append(arrays[0])
        sizes.append(0)
    count = triton.cdiv(max(sizes), 1024)
    flags = torch.empty(max(count, 1), device=arrays[0].device, dtype=torch.int32)
    if count:
        _finite_flags[(count,)](*arrays, flags, *sizes, 1024)
    else:
        flags.fill_(1)
    return flags
