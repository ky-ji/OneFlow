"""Warm time projections are exact, and a changed validated grid invalidates them."""

from types import SimpleNamespace

import torch

from oneflow_policy.infer.openwam.invariants import TimePrecomputation


class Embedding(torch.nn.Module):
    def forward(self, times):
        return torch.stack((times, times * 0.5, times.sin(), times.cos()), -1)


class Projection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 24)

    def forward(self, value):
        return self.linear(value).reshape(-1, 6, 4)


@torch.no_grad()
def test_grid_change_recomputes_native_time_projections_without_changing_fallback():
    torch.manual_seed(77)
    embedding, projection = Embedding(), Projection()
    # Modules are identity-hashable and support the same modulation lookup as native blocks.
    blocks = [torch.nn.Module() for _ in range(2)]
    for block in blocks:
        block.modulation = torch.randn(1, 6, 4)
    action = SimpleNamespace(time_embedding=embedding, time_projection=projection, blocks=blocks)
    engine = SimpleNamespace(action=action, dtype=torch.float32)
    native_embed, native_project = embedding.forward, projection.forward
    cache = TimePrecomputation(engine)
    grid = torch.arange(11, dtype=torch.float64).flip(0)[:, None].repeat(1, 2)
    for revision in (0, 0, 1):
        current = grid.clone()
        if revision:
            current[4, 1] += 0.125
        sampler = SimpleNamespace(signature=tuple(map(tuple, current.tolist())))
        op = SimpleNamespace(schedule=current)
        times = current[:-1, 1].float()
        expected = native_project(native_embed(times))
        with cache.refinement(op, sampler):
            embedded = embedding(times)
            torch.testing.assert_close(projection(embedded), expected, atol=0, rtol=0)
            for block in blocks:
                for actual, reference in zip(
                    cache.active["fields"][block], (block.modulation + expected).chunk(6, dim=1)
                ):
                    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        assert cache.active is None
        torch.testing.assert_close(embedding(times[:1]), native_embed(times[:1]), atol=0, rtol=0)
    assert cache.primes == 2
    cache.close()
    assert embedding.forward == native_embed and projection.forward == native_project
