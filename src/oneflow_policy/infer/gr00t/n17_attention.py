"""Explicit cuDNN SDPA lowering for pinned Torch 2.9 N1.7 compiled eval graphs."""

from oneflow_policy.infer.common.attention import cudnn_attention


def small_or_cudnn_attention(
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
    from oneflow_policy.infer.gr00t.n17_small_attention import small_attention, supported

    if attn_mask is None and not is_causal and dropout_p == 0 and supported(query, key, value):
        return small_attention(
            query, key, value, query.shape[-1] ** -0.5 if scale is None else scale
        )
    return cudnn_attention(
        query, key, value, attn_mask, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa
    )
