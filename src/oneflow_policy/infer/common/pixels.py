# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact uint8 normalization lookup and Qwen image patch arrangement on CUDA.

Resize still uses the native CPU implementation. The 256-value table is built
by the native normalization method, preserving its FP32 arithmetic exactly.
Adapted patch indexing from Transformers Qwen2VLImageProcessorFast (4.57.3).
"""

import triton
import triton.language as tl


@triton.jit
def normalize_qwen_patches(
    image,
    table,
    output,
    H: tl.constexpr,
    W: tl.constexpr,
    PS: tl.constexpr,
    TP: tl.constexpr,
    MERGE: tl.constexpr,
    TOTAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    patch_dim = 3 * TP * PS * PS
    row, feature = i // patch_dim, i % patch_dim
    gh, gw = H // PS, W // PS
    batch, patch = row // (gh * gw), row % (gh * gw)
    group = patch // (MERGE * MERGE)
    y = (group // (gw // MERGE) * MERGE + patch // MERGE % MERGE) * PS
    x = (group % (gw // MERGE) * MERGE + patch % MERGE) * PS
    channel = feature // (TP * PS * PS)
    y += feature // PS % PS
    x += feature % PS
    index = ((batch * 3 + channel) * H + y) * W + x
    value = tl.load(image + index, i < TOTAL, other=0).to(tl.int32)
    normalized = tl.load(table + channel * 256 + value)
    tl.store(output + i, normalized, i < TOTAL)
