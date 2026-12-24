"""Bounded graph slots selected by stage count, with exact layout validation.

Buckets bound resident graphs; they do not pad a trajectory or its timestep grid.
Within a bucket GraphForward recaptures if any shape/stride/dtype changes.
"""

from oneflow_policy.infer.common.execution import GraphForward


class ShapeGraphForward:
    def __init__(self, forward, *, stages, bounds=(4, 8, 10, 20), pool=None):
        if not bounds or any(type(x) is not int or x < 1 for x in bounds):
            raise ValueError("Graph bucket bounds must be positive integers")
        if tuple(sorted(set(bounds))) != tuple(bounds):
            raise ValueError("Graph bucket bounds must be strictly increasing")
        self.forward, self.stages, self.bounds = forward, stages, tuple(bounds)
        self._pool, self.slots = pool, {}
        self.eager_calls = 0

    def bucket(self, rows):
        if type(rows) is not int or rows < 1:
            raise ValueError("Stage rows must be a positive integer")
        return next((bound for bound in self.bounds if rows <= bound), None)

    @property
    def pool(self):
        return self._pool

    @pool.setter
    def pool(self, value):
        self.clear()
        self._pool = value

    @property
    def captures(self):
        return sum(graph.captures for graph in self.slots.values())

    @property
    def replays(self):
        return sum(graph.replays for graph in self.slots.values())

    def clear(self):
        for graph in self.slots.values():
            graph.clear()
        self.slots.clear()

    def __call__(self, **kwargs):
        bucket = self.bucket(self.stages(kwargs))
        if bucket is None:
            # Explicit bounded-memory fallback, with the same optimized forward.
            self.eager_calls += 1
            return self.forward(**kwargs)
        if bucket not in self.slots:
            self.slots[bucket] = GraphForward(self.forward, pool=self.pool)
        graph = self.slots[bucket]
        if graph.forward is not self.forward:
            graph.clear()
            graph.forward = self.forward
        return graph(**kwargs)
