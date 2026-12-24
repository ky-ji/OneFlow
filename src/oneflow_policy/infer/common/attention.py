"""Dropout-free cuDNN SDPA lowering for pinned Torch 2.9 compiled eval graphs."""

import torch


def cudnn_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    if dropout_p != 0:
        raise ValueError("cuDNN lowering is for dropout-free eval only")
    if not enable_gqa and query.shape[1] != key.shape[1]:
        raise ValueError("Grouped attention must be explicitly enabled")
    if attn_mask is not None and attn_mask.dtype == torch.bool:
        attn_mask = torch.zeros_like(attn_mask, dtype=query.dtype).masked_fill(
            ~attn_mask, float("-inf")
        )
    return torch.ops.aten._scaled_dot_product_cudnn_attention.default(
        query, key, value, attn_mask, False, 0.0, is_causal, False, scale=scale
    )[0]
