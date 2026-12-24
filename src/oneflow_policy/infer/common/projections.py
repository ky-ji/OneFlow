"""Read-only module views and request-shared condition projections."""

import copy
import torch


def _replica(module, device, primary):
    return module if device == primary else copy.deepcopy(module).to(device).eval()


def _view(module):
    view = copy.copy(module)
    view._modules = module._modules.copy()
    return view


class _SharedProjection(torch.nn.Module):
    """Project one request's shared condition and broadcast over its stages."""

    def __init__(self, native):
        super().__init__()
        self.native = native
        self.eval()

    def forward(self, value):
        # Only used by adapters that establish identical conditioning rows.
        result = self.native(value[:1])
        return result.expand(len(value), *result.shape[1:])


def _wam_condition_view(backbone):
    local = _view(backbone)
    local.text_embedding = _SharedProjection(backbone.text_embedding)
    blocks = []
    for block in backbone.blocks:
        view = _view(block)
        attention = _view(block.cross_attn)
        attention.k = _SharedProjection(block.cross_attn.k)
        attention.v = _SharedProjection(block.cross_attn.v)
        view.cross_attn = attention
        blocks.append(view)
    local.blocks = torch.nn.ModuleList(blocks)
    return local
