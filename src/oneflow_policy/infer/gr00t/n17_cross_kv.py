"""Pack same-input cross-attention K/V projections across DiT layers.

The bank is recomputed at the start of every velocity call. It stores only
request-local intermediates and is intended for serial inference/graph replay.
"""

from oneflow_policy.infer.gr00t.n17_options import current_options

import torch
import torch.nn.functional as F


class PackedLinear(torch.nn.Module):
    def __init__(self, projections):
        super().__init__()
        self.register_buffer("weight", torch.cat([p.weight.detach() for p in projections]))
        self.register_buffer(
            "bias",
            None
            if projections[0].bias is None
            else torch.cat([p.bias.detach() for p in projections]),
        )

    def forward(self, value):
        return F.linear(value, self.weight, self.bias)


class CrossKVBank(torch.nn.Module):
    def __init__(self, source, groups, indices, stages, *, batch=1):
        super().__init__()
        self.stages, self.groups, self.indices = stages, groups, indices
        # The warm single-robot small-attention kernel accepts a zero batch
        # stride. Keep the request's shared KV once instead of materializing it
        # four times before every cross-attention layer.
        self.share_views = (
            current_options().small_attention
            and stages == 4
            and batch == 1
            and source.action_horizon == 40
            and all(
                source.model.transformer_blocks[layer].attn1.heads == 32
                and source.model.transformer_blocks[layer].attn1.to_q.out_features == 1536
                for group in groups
                for layer in group
            )
        )
        projectors = []
        for layers in groups:
            projector = PackedLinear(
                [
                    p
                    for index in layers
                    for p in (
                        source.model.transformer_blocks[index].attn1.to_k,
                        source.model.transformer_blocks[index].attn1.to_v,
                    )
                ]
            )
            projectors.append(projector)
        self.projectors = torch.nn.ModuleList(projectors)
        self.outputs = ()
        self.eval()

    def prepare(self, features):
        batch = len(features) // self.stages
        self.outputs = tuple(
            projection(features[:batch].index_select(1, indices)).reshape(
                batch, len(indices), len(group), -1
            )
            for projection, indices, group in zip(self.projectors, self.indices, self.groups)
        )


class CrossKVSlot(torch.nn.Module):
    def __init__(self, bank, group, slot):
        super().__init__()
        self.bank, self.group, self.slot = bank, group, slot

    def forward(self, value):
        projected = self.bank.outputs[self.group][:, :, self.slot]
        if self.bank.share_views and len(projected) == 1 and projected.shape[1] in (10, 80):
            return projected.expand(self.bank.stages, -1, -1)
        return projected.repeat(self.bank.stages, 1, 1)


def install_packed_cross_kv(local, source, image_mask, attention_mask, stages):
    if not torch.equal(image_mask, image_mask[:1].expand_as(image_mask)) or not torch.equal(
        attention_mask, attention_mask[:1].expand_as(attention_mask)
    ):
        return None
    indices = (
        torch.nonzero((~image_mask[0]) & attention_mask[0], as_tuple=True)[0],
        torch.nonzero(image_mask[0] & attention_mask[0], as_tuple=True)[0],
    )
    if any(len(index) == 0 for index in indices):
        return None
    groups = [[], []]
    for index in range(0, len(local.model.transformer_blocks), 2):
        group = int(index % (2 * local.model.attend_text_every_n_blocks) != 0)
        groups[group].append(index)
    if any(not group for group in groups):
        return None
    bank = CrossKVBank(source, groups, indices, stages, batch=len(image_mask) // stages)
    for group_index, group in enumerate(groups):
        for slot, layer in enumerate(group):
            local.model.transformer_blocks[layer].attn1.to_kv = CrossKVSlot(bank, group_index, slot)
    return bank
