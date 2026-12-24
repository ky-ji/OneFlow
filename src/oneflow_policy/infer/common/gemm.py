"""Small-token Wan GEMMs with FP32 accumulation and explicit Tensor Core dots.

FP32 inputs/outputs stay FP32. Exact BF16-representable weights use three BF16
components of each fresh FP32 activation; general FP32 weights use TF32x3.
There is no global precision switch or loss of weight bits. Changed reduction
order requires the checkpoint replay gate. Weights and activations remain fresh.
"""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.autotune(
    configs=[
        triton.Config({"BM": 32, "BN": 64, "BK": 32}, num_warps=4, num_stages=3),
        triton.Config({"BM": 32, "BN": 128, "BK": 32}, num_warps=4, num_stages=3),
        triton.Config({"BM": 64, "BN": 64, "BK": 32}, num_warps=4, num_stages=3),
        triton.Config({"BM": 64, "BN": 128, "BK": 32}, num_warps=8, num_stages=3),
        triton.Config({"BM": 32, "BN": 64, "BK": 64}, num_warps=4, num_stages=3),
        triton.Config({"BM": 32, "BN": 128, "BK": 64}, num_warps=4, num_stages=3),
        triton.Config({"BM": 128, "BN": 32, "BK": 32}, num_warps=4, num_stages=2),
        triton.Config({"BM": 128, "BN": 64, "BK": 32}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 64, "BK": 64}, num_warps=8, num_stages=2),
    ],
    key=["M", "N", "K", "SPLIT", "FP32", "EXACT_BF16", "BIAS", "GELU", "BF16"],
)
@triton.jit
def _gemm(
    X,
    W,
    P,
    B,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT: tl.constexpr,
    FP32: tl.constexpr,
    EXACT_BF16: tl.constexpr,
    BIAS: tl.constexpr,
    GELU: tl.constexpr,
    BF16: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    part = tl.program_id(2)
    reduction = part * BK + tl.arange(0, BK)
    accumulator = tl.zeros((BM, BN), tl.float32)
    for _ in range(triton.cdiv(K, BK * SPLIT)):
        x = tl.load(
            X + rows[:, None] * K + reduction[None, :],
            (rows[:, None] < M) & (reduction[None, :] < K),
            0,
        )
        w = tl.load(
            W + columns[None, :] * K + reduction[:, None],
            (columns[None, :] < N) & (reduction[:, None] < K),
            0,
        )
        if EXACT_BF16:
            # Checkpoint weights promoted to FP32 can still be exactly BF16.
            # Represent each fresh FP32 activation by three BF16 components;
            # retain its low mantissa instead of downcasting the activation.
            high = x.to(tl.bfloat16)
            residual = x - high.to(tl.float32)
            middle = residual.to(tl.bfloat16)
            low = (residual - middle.to(tl.float32)).to(tl.bfloat16)
            w = w.to(tl.bfloat16)
            accumulator = tl.dot(low, w, accumulator)
            accumulator = tl.dot(middle, w, accumulator)
            accumulator = tl.dot(high, w, accumulator)
        else:
            accumulator = tl.dot(x, w, accumulator, input_precision="tf32x3")
        reduction += BK * SPLIT
    if SPLIT == 1:
        if BIAS:
            accumulator += tl.load(B + columns, columns < N, 0).to(tl.float32)[None, :]
        accumulator = _activate(accumulator, GELU, BF16)
    tl.store(
        P + part * M * N + rows[:, None] * N + columns[None, :],
        accumulator,
        (rows[:, None] < M) & (columns[None, :] < N),
    )


@triton.jit
def _activate(value, GELU: tl.constexpr, BF16: tl.constexpr):
    # Retain native Linear's rounding boundary before GELU in BF16 mode.
    if BF16:
        value = value.to(tl.bfloat16).to(tl.float32)
    if GELU:
        z = 0.7978845608028654 * (value + 0.044715 * value * value * value)
        value = 0.5 * value * (1 + 2 / (1 + tl.exp(2 * -z)) - 1)
    return value


@triton.jit
def _finish(
    P,
    B,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    SPLIT: tl.constexpr,
    BIAS: tl.constexpr,
    GELU: tl.constexpr,
    BF16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < M * N
    value = tl.full((BLOCK,), 0, tl.float32)
    for part in range(SPLIT):
        value += tl.load(P + part * M * N + offsets, valid, 0)
    if BIAS:
        value += tl.load(B + offsets % N, valid, 0).to(tl.float32)
    tl.store(Y + offsets, _activate(value, GELU, BF16), valid)


def linear(value, weight, bias=None, *, gelu=False, bf16_weight=False):
    """Native Linear layout; deterministic split-K reduction without atomics."""

    def fallback():
        native_weight = (
            weight.float()
            if bf16_weight and value.dtype == torch.float32 and weight.dtype == torch.bfloat16
            else weight
        )
        result = F.linear(value, native_weight, bias)
        return F.gelu(result, approximate="tanh") if gelu else result

    if (
        not value.is_cuda
        or value.dtype not in (torch.float32, torch.bfloat16)
        or (
            weight.dtype != value.dtype
            and not (
                bf16_weight and value.dtype == torch.float32 and weight.dtype == torch.bfloat16
            )
        )
        or weight.device != value.device
        or not value.is_contiguous()
        or not weight.is_contiguous()
        or value.shape[-1] != weight.shape[1]
    ):
        return fallback()
    k, n = weight.shape[1], weight.shape[0]
    m = value.numel() // k
    # Very short state/time projections are memory bound; native GEMV wins.
    if m < 8 or min(k, n) < 256:
        return fallback()
    split = 4 if m <= 128 and k >= 3072 and n <= 8192 else 1
    result = torch.empty((*value.shape[:-1], n), device=value.device, dtype=value.dtype)
    partial = (
        result
        if split == 1
        else torch.empty((split, m, n), device=value.device, dtype=torch.float32)
    )
    _gemm[lambda meta: (triton.cdiv(m, meta["BM"]), triton.cdiv(n, meta["BN"]), split)](
        value,
        weight,
        partial,
        bias if bias is not None else partial,
        m,
        n,
        k,
        split,
        value.dtype == torch.float32,
        bf16_weight,
        bias is not None,
        gelu,
        value.dtype == torch.bfloat16,
    )
    if split == 1:
        return result
    _finish[(triton.cdiv(m * n, 512),)](
        partial,
        bias if bias is not None else partial,
        result,
        m,
        n,
        split,
        bias is not None,
        gelu,
        value.dtype == torch.bfloat16,
        512,
    )
    return result


class WeightStorageBudget:
    """One shared construction-time budget; leave room for K/V plans and graphs."""

    def __init__(self, *, reserve_bytes=6 * 1024**3):
        # Native VAE warmup can retain large inactive cuDNN workspaces.
        # Release only this process's unused cache before budgeting mirrors.
        torch.cuda.empty_cache()
        self.remaining = max(0, torch.cuda.mem_get_info()[0] - reserve_bytes)

    def pack(self, weight):
        size = weight.numel() * 2
        if size > self.remaining:
            return None
        packed = weight.detach().to(torch.bfloat16)
        self.remaining -= size
        return packed


class HardwareLinear(torch.nn.Module):
    def __init__(self, native, *, gelu=False, storage=None):
        super().__init__()
        self.native, self.gelu = native, gelu
        self.bf16_weight = (
            native.weight.is_cuda
            and native.weight.dtype == torch.float32
            and torch.equal(native.weight, native.weight.to(torch.bfloat16).to(torch.float32))
        )
        self.in_features, self.out_features = native.in_features, native.out_features
        self.register_buffer(
            "packed_weight",
            storage.pack(native.weight) if self.bf16_weight and storage is not None else None,
            persistent=False,
        )
        self.operation = linear
        self.eval()

    @property
    def weight(self):
        return self.native.weight

    @property
    def bias(self):
        return self.native.bias

    def forward(self, value):
        # Small/noncontiguous inputs keep the original native GEMV/fallback.
        eligible = value.is_cuda and value.is_contiguous() and value.dtype == torch.float32
        eligible = (
            eligible
            and value.numel() // self.in_features >= 8
            and min(self.in_features, self.out_features) >= 256
        )
        weight = self.packed_weight if eligible and self.packed_weight is not None else self.weight
        return self.operation(
            value, weight, self.bias, gelu=self.gelu, bf16_weight=self.bf16_weight
        )


def install(module, *, storage=None):
    """Modify only the engine's owned module views, retaining native parameters."""
    for name, child in tuple(module._modules.items()):
        if child is None:
            continue
        if isinstance(child, torch.nn.Linear) and min(child.weight.shape) >= 256:
            module._modules[name] = HardwareLinear(child, storage=storage)
        elif isinstance(child, torch.nn.Sequential) and (
            len(child) == 3
            and isinstance(child[0], torch.nn.Linear)
            and isinstance(child[1], torch.nn.GELU)
            and child[1].approximate == "tanh"
            and isinstance(child[2], torch.nn.Linear)
            and min(child[0].weight.shape) >= 256
        ):
            module._modules[name] = torch.nn.Sequential(
                HardwareLinear(child[0], gelu=True, storage=storage),
                HardwareLinear(child[2], storage=storage),
            ).eval()
        else:
            install(child, storage=storage)
