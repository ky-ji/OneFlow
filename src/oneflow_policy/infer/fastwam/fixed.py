"""Packaged, immutable FastWAM operator choices. No searches or launch files.

The accepted profile is opt-in and requires the original CUDA library family.
Unknown shapes use the portable tuned operators; their indices are never guessed.
"""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
import json
from pathlib import Path

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class FastWAMOptions:
    plan: str = "portable"
    cutlass_include: str | None = None
    condition_overlap: bool = True

    def __post_init__(self):
        if type(self.condition_overlap) is not bool:
            raise ValueError("condition_overlap must be boolean")
        if self.cutlass_include is not None and not isinstance(self.cutlass_include, str):
            raise TypeError("cutlass_include must be a path string")
        if self.plan not in ("portable", "accepted"):
            raise ValueError("FastWAM plan must be portable or accepted")


def accepted_plan():
    return json.loads(files("oneflow_policy.infer.fastwam").joinpath("accepted.json").read_text())


def validate_runtime(plan, *, torch_version, triton_version, capability, sms):
    actual = (torch_version, triton_version, list(capability), sms)
    expected = (plan["torch"], plan["triton"], plan["capability"], plan["sms"])
    if actual != expected:
        raise ValueError(f"Accepted FastWAM plan requires {expected}; got {actual}. Use portable.")


@lru_cache(maxsize=4)
def library(kind, include=None):
    from torch.utils.cpp_extension import load

    root = Path(__file__).parent
    if kind == "lt":
        path = load(
            name="oneflow_fixed_lt_v1",
            sources=[str(root / "lt_bf16_probe.cpp")],
            with_cuda=True,
            is_python_module=False,
            extra_ldflags=["-lcublasLt", "-lcudart"],
        )
        lib = ct.CDLL(path)
        lib.lt_create.argtypes = [ct.c_int] * 5
        lib.lt_create.restype = ct.c_void_p
        lib.lt_count.argtypes = [ct.c_void_p]
        lib.lt_run.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 6
        lib.lt_destroy.argtypes = [ct.c_void_p]
        lib.lt_error.restype = ct.c_char_p
        lib.cublasLtGetVersion.restype = ct.c_size_t
    else:
        if include is None or not (Path(include) / "cutlass/cutlass.h").is_file():
            raise ValueError(
                "Accepted plan requires cutlass_include pointing to CUTLASS 3.9.2/include"
            )
        version = (Path(include) / "cutlass/version.h").read_text()
        import re

        numbers = [
            int(re.search(r"#define CUTLASS_" + key + r"\s+(\d+)", version)[1])
            for key in ("MAJOR", "MINOR", "PATCH")
        ]
        if numbers != [3, 9, 2]:
            raise ValueError("Accepted plan requires CUTLASS 3.9.2")
        path = load(
            name="oneflow_fixed_cutlass_v1",
            sources=[str(root / "cutlass_bf16_resident.cu")],
            extra_include_paths=[str(Path(include).resolve())],
            extra_cuda_cflags=["-O3", "-std=c++17", "--expt-relaxed-constexpr"],
            with_cuda=True,
            is_python_module=False,
        )
        lib = ct.CDLL(path)
        lib.sk_create.argtypes = [ct.c_int] * 7
        lib.sk_create.restype = ct.c_void_p
        lib.sk_workspace.argtypes = [ct.c_void_p]
        lib.sk_workspace.restype = ct.c_size_t
        lib.sk_run.argtypes = [ct.c_void_p] * 7
        lib.sk_destroy.argtypes = [ct.c_void_p]
        lib.sk_error.restype = ct.c_char_p
    return lib


class MatmulPlan:
    def __init__(self, lib, x, weight, bias, choice, *, cutlass=False):
        self.lib, self.cutlass, self.ptr = lib, cutlass, None
        self.packed = choice["packed"]
        self.n = weight.shape[0]
        rows, width = x.numel() // x.shape[-1], x.shape[-1]
        if cutlass:
            self.ptr = lib.sk_create(
                choice["config"], rows, self.n, width, self.packed, choice["sms"], choice["splits"]
            )
            size = lib.sk_workspace(self.ptr) if self.ptr else 0
        else:
            self.ptr = lib.lt_create(rows, self.n, width, self.packed, bias is not None)
            self.index = choice["index"]
            size = 32 * 1024**2
            if self.ptr and not 0 <= self.index < lib.lt_count(self.ptr):
                self.close()
                raise RuntimeError("Recorded cuBLASLt heuristic is unavailable")
        if not self.ptr:
            error = lib.sk_error() if cutlass else lib.lt_error()
            raise RuntimeError(error.decode())
        if size > 64 * 1024**2:
            self.close()
            raise RuntimeError("Unexpected fixed-plan workspace size")
        self.workspace = torch.empty(max(1, size), dtype=torch.uint8, device=x.device)

    def __call__(self, x, weight, bias):
        output = torch.empty((*x.shape[:-1], self.n), device=x.device, dtype=x.dtype)
        args = (
            x.data_ptr(),
            weight.data_ptr(),
            0 if bias is None else bias.data_ptr(),
            output.data_ptr(),
            self.workspace.data_ptr(),
            torch.cuda.current_stream(x.device).cuda_stream,
        )
        status = (
            self.lib.sk_run(self.ptr, *args)
            if self.cutlass
            else self.lib.lt_run(self.ptr, self.index, *args)
        )
        if status:
            error = self.lib.sk_error() if self.cutlass else self.lib.lt_error()
            raise RuntimeError(error.decode())
        return output

    def close(self):
        if self.ptr:
            (self.lib.sk_destroy if self.cutlass else self.lib.lt_destroy)(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()


class FixedLinear:
    def __init__(self, native, choices, library, *, tile=None, plan_cache=None):
        self.native, self.choices, self.library, self.tile = native, choices, library, tile
        self.plans = {} if plan_cache is None else plan_cache
        self.weights, self.checked = {}, set()

    def __call__(self, x, weight, bias):
        rows = x.numel() // x.shape[-1]
        key = (rows, *weight.shape, bias is not None)
        choice = self.choices.get(key)
        if choice is None or not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous():
            return self.native(x, weight, bias)
        if key not in self.weights:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Prime fixed-plan shapes before graph capture")
            self.weights[key] = weight.t().contiguous() if choice["packed"] else weight
            if self.tile is None and key not in self.plans:
                self.plans[key] = MatmulPlan(self.library, x, weight, bias, choice)
        if self.tile is None:
            actual = self.plans[key](x, self.weights[key], bias)
        else:
            import triton
            from oneflow_policy.infer.fastwam.fixed_kernels import _small_m_projection

            n, k = weight.shape
            actual = torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
            _small_m_projection[
                (triton.cdiv(rows, self.tile["BM"]), triton.cdiv(n, self.tile["BN"]))
            ](
                x,
                self.weights[key],
                x if bias is None else bias,
                actual,
                rows,
                n,
                k,
                bias is not None,
                **self.tile,
                enable_fp_fusion=False,
            )
        if key not in self.checked:
            torch.testing.assert_close(actual, self.native(x, weight, bias), atol=0.04, rtol=0.02)
            self.checked.add(key)
        return actual


class Linear(torch.nn.Module):
    def __init__(self, native, projection):
        super().__init__()
        self.native, self.projection = native, projection
        self.eval()

    def forward(self, value):
        layer = self.native.native
        return self.projection(value, layer.weight, layer.bias)


class FFN(torch.nn.Module):
    def __init__(self, native, *, video, plan, lt, cutlass, plan_cache):
        super().__init__()
        self.native, self.video, self.plan, self.lt, self.cutlass = native, video, plan, lt, cutlass
        self.plan_cache = plan_cache
        self.up = self.down = self.weights = None
        self.eval()

    def forward(self, x):
        if tuple(x.shape[:2]) != ((1, 120) if self.video else (10, 32)):
            return self.native(x)
        first, _, second = self.native.native
        geometry = ((14336, 3072), (3072, 14336)) if self.video else ((4096, 1024), (1024, 4096))
        if (tuple(first.weight.shape), tuple(second.weight.shape)) != geometry or not x.is_cuda:
            return self.native(x)
        if self.weights is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Prime FFN before graph capture")
            self.weights = (first.weight.t().contiguous(), second.weight.t().contiguous())
            if self.video:
                if "video_up" not in self.plan_cache:
                    self.plan_cache["video_up"] = MatmulPlan(
                        self.cutlass,
                        x,
                        first.weight,
                        first.bias,
                        self.plan["coupled_ffn"]["video"],
                        cutlass=True,
                    )
                self.up = self.plan_cache["video_up"]
                choice = next(
                    row["selected"]
                    for row in self.plan["lt"]
                    if row.get("expert") == "video"
                    and row["shape"] == [120, *second.weight.shape, True]
                )
                hidden = F.linear(x, first.weight, first.bias)
                if "video_down" not in self.plan_cache:
                    self.plan_cache["video_down"] = MatmulPlan(
                        self.lt, hidden, second.weight, second.bias, choice
                    )
                self.down = self.plan_cache["video_down"]
                self.weights = (
                    self.weights[0],
                    self.weights[1] if choice["packed"] else second.weight,
                )
            actual = self.run(x)
            torch.testing.assert_close(actual, self.native(x), atol=0.04, rtol=0.02)
            return actual
        return self.run(x)

    def run(self, x):
        from oneflow_policy.infer.common.wan_execution import tuned_linear

        first, _, second = self.native.native
        if self.video:
            return self.down(self.up(x, self.weights[0], first.bias), self.weights[1], second.bias)
        import triton
        from oneflow_policy.infer.fastwam.fixed_kernels import _action_up_gelu

        m, k, n = x.numel() // x.shape[-1], x.shape[-1], first.weight.shape[0]
        tile = self.plan["coupled_ffn"]["action"]
        hidden = torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
        _action_up_gelu[(triton.cdiv(m, tile["BM"]), triton.cdiv(n, tile["BN"]))](
            x, self.weights[0], first.bias, hidden, m, n, k, **tile, enable_fp_fusion=False
        )
        return tuned_linear(hidden, second.weight, second.bias)


def install(engine, options):
    """Install only on engine-owned views, with strict runtime identity checks."""
    engine.options = options
    engine.plan_record = dict(
        name="portable", hardware=engine.hardware.record(), validation="checkpoint_not_run"
    )
    if options.plan == "portable":
        return
    import triton
    from oneflow_policy.infer.common.wan import PackedQKV
    from oneflow_policy.infer.common.wan_execution import TunedLinear, tuned_linear
    from oneflow_policy.infer.fastwam import fixed_kernels, kernels

    plan = accepted_plan()
    properties = torch.cuda.get_device_properties(next(engine.model.parameters()).device)
    validate_runtime(
        plan,
        torch_version=torch.__version__,
        triton_version=triton.__version__,
        capability=(properties.major, properties.minor),
        sms=properties.multi_processor_count,
    )
    lt = library("lt")
    if lt.cublasLtGetVersion() != plan["cublaslt_version"]:
        raise ValueError("cuBLASLt version differs from accepted plan; use portable")
    cutlass = library("cutlass", options.cutlass_include)
    for expert_name, expert in (("video", engine.video), ("action", engine.action)):
        # All layers within this expert run on one stream. Workspace reuse is safe
        # within that stream; the other expert has a separate cache.
        plan_cache = {}
        for block in expert.blocks[:-1] if expert_name == "video" else expert.blocks:
            block.ffn = FFN(
                block.ffn,
                video=expert_name == "video",
                plan=plan,
                lt=lt,
                cutlass=cutlass,
                plan_cache=plan_cache,
            )
        if expert_name == "video":
            choices = {
                tuple(row["shape"]): row["selected"]
                for row in plan["projections"]
                if row.get("expert") == "video_projections"
            }
            uses = {
                (row["projection"], row["rows"]): row["use"]
                for row in plan["projections"]
                if "projection" in row
            }
            for path, module in list(expert.named_modules()):
                if isinstance(module, PackedQKV) and uses.get(("video." + path, 120), False):
                    module.linear = FixedLinear(module.linear, choices, lt, plan_cache=plan_cache)
                for field, child in list(module._modules.items()):
                    if isinstance(child, TunedLinear) and uses.get(
                        ("video." + path + "." + field, 120), False
                    ):
                        module._modules[field] = Linear(
                            child, FixedLinear(tuned_linear, choices, lt, plan_cache=plan_cache)
                        )
        else:
            for block in expert.blocks:
                packed = block.self_attn.q.packed
                for group, target, field in (
                    ("qkv", packed, "linear"),
                    ("self_output", block.self_attn, "o"),
                    ("cross_query", block.cross_attn.native, "q"),
                    ("cross_output", block.cross_attn.native, "o"),
                ):
                    choice, tile = plan["action_projections"][group], plan["action_triton"][group]
                    if choice is None and tile is None:
                        continue
                    native = getattr(target, field)
                    weight = packed.weight if group == "qkv" else native.native.weight
                    n, k = tuple(weight.shape)
                    has_bias = (packed.bias if group == "qkv" else native.native.bias) is not None
                    expected_rows, expected_n, expected_k = plan["action_projection_shapes"][group]
                    if (n, k, has_bias) != (expected_n, expected_k, True):
                        continue
                    choices = {
                        (expected_rows, expected_n, expected_k, True): dict(
                            packed=True if tile else bool(choice[0]),
                            index=0 if tile else choice[1],
                        )
                    }
                    projection = FixedLinear(
                        native if group == "qkv" else tuned_linear,
                        choices,
                        lt,
                        tile=tile,
                        plan_cache=plan_cache,
                    )
                    setattr(
                        target, field, projection if group == "qkv" else Linear(native, projection)
                    )
    checked = set()

    def rotary(*args):
        actual = fixed_kernels.rotary(*args)
        key = (tuple(args[0].shape), args[2].data_ptr())
        if key not in checked:
            for a, b in zip(actual, kernels.paired_rms_rope(*args)):
                torch.testing.assert_close(a, b, atol=0.04, rtol=0.02)
            checked.add(key)
        return actual

    engine.rotary = rotary
    selections = {json.dumps(row["key"]): row["selected"] for row in plan["attention"]}
    attention_checked = set()

    def attention(q, pk, pv, ak, av, heads, counts=None, *, key_tile=64):
        key = json.dumps(
            (
                tuple((tuple(x.shape), x.stride()) for x in (q, pk, pv, ak, av)),
                heads,
                counts is not None,
                key_tile,
            )
        )
        choice = selections.get(key)
        if choice is None:
            return kernels.shared_prefix_attention(
                q, pk, pv, ak, av, heads, counts, key_tile=key_tile
            )
        actual = fixed_kernels.attention(q, pk, pv, ak, av, heads, counts, *choice)
        if key not in attention_checked:
            expected = kernels.shared_prefix_attention(
                q, pk, pv, ak, av, heads, counts, key_tile=key_tile
            )
            torch.testing.assert_close(actual, expected, atol=0.015625, rtol=0.01)
            attention_checked.add(key)
        return actual

    for expert in (engine.video, engine.action):
        for block in expert.blocks:
            block.cross_attn.attention = attention
    engine.plan_record = dict(
        name=plan["name"],
        validation="checkpoint_not_run",
        fallback="portable for unrecorded shapes",
    )
    if options.condition_overlap and engine.gpu_image is not None:
        from oneflow_policy.infer.fastwam.overlap import install as install_overlap

        install_overlap(engine, engine.model)
