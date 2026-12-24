"""Request-local broadcasting requires a genuinely shared batch stride."""

import torch
from oneflow_policy.infer.common.wan_execution import CrossPrefix, TextPrefix


class RecordingLinear(torch.nn.Linear):
    def __init__(self):
        super().__init__(4, 4)
        self.batches = []

    def forward(self, value):
        self.batches.append(len(value))
        return super().forward(value)


def test_text_state_is_fresh_and_only_zero_stride_batches_are_shared():
    torch.manual_seed(81)
    native = RecordingLinear()
    prefix = TextPrefix(native)
    prefix.share_batch = True
    text = torch.randn(1, 2, 4)
    prefix.prime(text, torch.arange(2))
    first = torch.cat((text, torch.randn(1, 1, 4)), 1).expand(10, -1, -1)
    native.batches.clear()
    actual = prefix(first)
    assert native.batches == [1] and actual.stride(0) == 0
    torch.testing.assert_close(actual, native(first))
    changed = first[:1].clone()
    changed[:, -1] += 1
    refreshed = prefix(changed.expand(10, -1, -1))
    assert not torch.equal(actual[:, -1], refreshed[:, -1])
    distinct = first.clone()
    distinct[:, -1] += torch.arange(10)[:, None]
    native.batches.clear()
    result = prefix(distinct)
    assert native.batches == [10]
    torch.testing.assert_close(result, native(distinct))


def test_cross_state_broadcast_preserves_heads_and_distinct_state_fallback():
    torch.manual_seed(82)
    native = torch.nn.Module()
    native.q, native.k, native.v, native.o = [RecordingLinear() for _ in range(4)]
    native.norm_q, native.norm_k = torch.nn.Identity(), torch.nn.Identity()
    native.num_heads, native.attn_head_dim = 2, 2
    prefix = CrossPrefix(native)
    prefix.prime(torch.randn(1, 2, 4))
    context = torch.randn(1, 3, 4).expand(10, -1, -1)
    value = torch.randn(1, 3, 4).expand(10, -1, -1)
    expected = prefix(value, context)
    prefix.share_batch = True
    native.k.batches.clear()
    native.v.batches.clear()
    actual = prefix(value, context)
    assert native.k.batches == native.v.batches == [1]
    torch.testing.assert_close(actual, expected)
    distinct = context.clone()
    distinct[:, -1] += torch.arange(10)[:, None]
    native.k.batches.clear()
    native.v.batches.clear()
    actual = prefix(value, distinct)
    assert native.k.batches == native.v.batches == [10]
    prefix.share_batch = False
    torch.testing.assert_close(actual, prefix(value, distinct))
