"""Immutable OpenWAM cuBLASLt choices with portable fallbacks for new shapes."""

from importlib.resources import files
import json
import torch
from torch.nn import functional as F
from oneflow_policy.infer.fastwam.fixed import FixedLinear, Linear, library
from oneflow_policy.infer.common.wan import PackedQKV
from oneflow_policy.infer.common.wan_execution import TunedLinear


class FFN(torch.nn.Module):
    def __init__(self, native, up, down, selected):
        super().__init__()
        self.native, self.up, self.down, self.selected = native, up, down, selected
        self.checked = set()
        self.eval()

    def forward(self, x):
        rows = x.numel() // x.shape[-1]
        if not self.selected.get(rows, False):
            return self.native(x)
        first, _, second = self.native.native
        hidden = F.gelu(self.up(x, first.weight, first.bias), approximate="tanh")
        result = self.down(hidden, second.weight, second.bias)
        if rows not in self.checked:
            torch.testing.assert_close(result, self.native(x), atol=0.04, rtol=0.02)
            self.checked.add(rows)
        return result


def _load_plan(plan_name):
    root = files("oneflow_policy.infer.openwam")
    plan = json.loads(root.joinpath(plan_name + ".json").read_text())
    base_name = plan.get("extends")
    if base_name is not None:
        base = json.loads(root.joinpath(base_name + ".json").read_text())
        lt_rows = [dict(row) for row in base["lt"]]
        overrides = plan.get("lt_overrides", [])
        for override in overrides:
            matched = False
            for idx, row in enumerate(lt_rows):
                if (
                    (
                        "expert" in override
                        and row.get("expert") == override["expert"]
                        and row.get("shape") == override["shape"]
                    )
                    or (
                        "projection" in override
                        and row.get("projection") == override["projection"]
                        and row.get("rows") == override["rows"]
                    )
                    or (
                        "layer" in override
                        and row.get("layer") == override["layer"]
                        and row.get("rows") == override["rows"]
                    )
                ):
                    lt_rows[idx] = dict(override)
                    matched = True
                    break
            if not matched:
                lt_rows.append(dict(override))
        merged = {**base, **{k: v for k, v in plan.items() if k not in ("extends", "lt_overrides")}}
        merged["lt"] = lt_rows
        return merged
    return plan


def install_fixed(engine, *, plan_name="accepted", cutlass_include=None):
    import triton

    plan = _load_plan(plan_name)
    device = next(engine.architecture.parameters()).device
    props = torch.cuda.get_device_properties(device)
    actual = (
        torch.__version__,
        triton.__version__,
        [props.major, props.minor],
        props.multi_processor_count,
    )
    expected = (plan["torch"], plan["triton"], plan["capability"], plan["sms"])
    if actual != expected:
        raise ValueError(f"Accepted OpenWAM plan requires {expected}; got {actual}. Use portable.")
    if plan.get("features", {}).get("metadata_watch", False):
        import sys

        if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
            raise ValueError("The accepted metadata watcher requires CPython 3.12; use portable")
    lib = library("lt")
    if lib.cublasLtGetVersion() != plan["cublaslt"]:
        raise ValueError("Accepted OpenWAM cuBLASLt version mismatch; use portable")
    choices = {}
    layers, projections = {}, {}
    for row in plan["lt"]:
        if "expert" in row:
            choices.setdefault(row["expert"], {})[tuple(row["shape"])] = row["selected"]
        elif "layer" in row:
            layers.setdefault(row["layer"], {})[row["rows"]] = row["use"]
        elif "projection" in row:
            projections.setdefault(row["projection"], {})[row["rows"]] = row["use"]
    caches = {}
    fused_ffn = "coupled_ffn" in plan
    engine.features.update(plan.get("features", {}))
    cutlass = library("cutlass", cutlass_include) if fused_ffn else None
    engine.reuse_rope_partner = plan.get("rope_partner_reuse", False)

    def projection(native, expert, selected=None):
        selected_choices = {
            key: value
            for key, value in choices.get(expert, {}).items()
            if selected is None or selected.get(key[0], False)
        }
        return FixedLinear(native, selected_choices, lib, plan_cache=caches.setdefault(expert, {}))

    for name, expert in (("video", engine.video.dit), ("action", engine.action)):
        expert.text_embedding.share_batch = plan.get("shared_state", False)
        for block in expert.blocks:
            block.cross_attn.share_batch = plan.get("shared_state", False)
        for index, block in enumerate(expert.blocks):
            if name == "video" and index == len(expert.blocks) - 1:
                continue
            if name == "video" and fused_ffn:
                from oneflow_policy.infer.fastwam.fixed import FFN as FusedFFN

                block.ffn = FusedFFN(
                    block.ffn,
                    video=True,
                    plan=plan,
                    lt=lib,
                    cutlass=cutlass,
                    plan_cache=caches.setdefault("ffn_video", {}),
                )
                continue
            block.ffn = FFN(
                block.ffn,
                projection(F.linear, name),
                projection(F.linear, name),
                layers.get(f"{name}.{index}", {}),
            )
        for path, parent in list(expert.named_modules()):
            if isinstance(parent, PackedQKV):
                parent.linear = projection(
                    parent.linear, name + "_projections", projections.get(name + "." + path, {})
                )
            for field, module in list(parent._modules.items()):
                if isinstance(module, TunedLinear):
                    from oneflow_policy.infer.common.wan_execution import tuned_linear

                    parent._modules[field] = Linear(
                        module,
                        projection(
                            tuned_linear,
                            name + "_projections",
                            projections.get(name + "." + path + "." + field, {}),
                        ),
                    )
    if "cross_attention" in plan:
        from oneflow_policy.infer.fastwam import fixed_kernels, kernels

        def attention(choice):
            checked = set()

            def forward(q, pk, pv, ak, av, heads, counts=None, **kwargs):
                bm, bn, warps, flatten = choice
                flatten = flatten and len(q) > 1
                if flatten and (not q.is_contiguous() or ak.stride(0) != 0 or av.stride(0) != 0):
                    return kernels.shared_prefix_attention(
                        q, pk, pv, ak, av, heads, counts, **kwargs
                    )
                result = fixed_kernels.attention(
                    q, pk, pv, ak, av, heads, counts, bm, bn, warps, flatten
                )
                key = tuple((tuple(x.shape), tuple(x.stride())) for x in (q, pk, pv, ak, av))
                if key not in checked:
                    reference = kernels.shared_prefix_attention(
                        q, pk, pv, ak, av, heads, counts, **kwargs
                    )
                    torch.testing.assert_close(result, reference, atol=0.015625, rtol=0.01)
                    checked.add(key)
                return result

            return forward

        for name, expert in (("video", engine.video.dit), ("action", engine.action)):
            forward = attention(plan["cross_attention"][name])
            for block in expert.blocks:
                block.cross_attn.attention = forward
    engine.plan_record = dict(
        name=plan["name"], provenance=plan["provenance"], fallback="portable for unrecorded shapes"
    )
