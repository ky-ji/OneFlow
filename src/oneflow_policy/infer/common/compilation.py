"""Static BF16 compilation with explicit rounding and attention selection."""

from types import FunctionType

import torch
import torch.nn.functional as F


def compile_with_attention(forward, options, attention):
    counts = []

    def backend(graph, inputs):
        count = 0
        for node in graph.graph.nodes:
            if node.op == "call_function" and node.target is F.scaled_dot_product_attention:
                node.target = attention
                count += 1
        graph.recompile()
        counts.append(count)
        return torch._inductor.compile(graph, inputs, options=options)

    compiled = torch.compile(forward, backend=backend, fullgraph=True, dynamic=False)
    compiled._oneflow_attention_rewrites = counts
    return compiled


def compile_bf16(forward, *, gemm_backends=None, attention=None):
    # Each bounded executor owns its Dynamo frame cache; disk artifacts can share.
    forward = FunctionType(
        forward.__code__.replace(),
        forward.__globals__,
        forward.__name__,
        forward.__defaults__,
        forward.__closure__,
    )
    options = torch._inductor.list_mode_options("max-autotune-no-cudagraphs")
    options.update(emulate_precision_casts=True)
    options["triton.cudagraphs"] = False
    if gemm_backends:
        if gemm_backends not in ("ATEN", "TRITON", "ATEN,TRITON"):
            raise ValueError("Unsupported GEMM backend selection")
        options["max_autotune_gemm_backends"] = gemm_backends
    if attention is not None:
        return compile_with_attention(forward, options, attention)
    return torch.compile(forward, fullgraph=True, dynamic=False, options=options)
