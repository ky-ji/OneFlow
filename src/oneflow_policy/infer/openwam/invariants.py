"""Native action-time projections indexed by the fully validated CPU grid."""

from contextlib import contextmanager


class TimePrecomputation:
    def __init__(self, engine):
        self.engine = engine
        self.key = self.value = self.active = None
        self.primes = 0
        action = engine.action
        self.embedding = action.time_embedding.forward
        self.projection = action.time_projection.forward
        action.time_embedding.forward = self.embed
        action.time_projection.forward = self.project

    def embed(self, times):
        if self.active is not None and tuple(times.shape) == (10,):
            return self.active["embedding"]
        return self.embedding(times)

    def project(self, value):
        if self.active is not None and value is self.active["embedding"]:
            return self.active["projection"]
        return self.projection(value)

    @contextmanager
    def refinement(self, op, sampler):
        key = (sampler.signature, self.engine.dtype)
        if len(op.schedule) != 11:
            yield
            return
        if key != self.key:
            times = op.schedule[:-1, 1].to(self.engine.dtype)
            embedding = self.embedding(times)
            projection = self.projection(embedding)
            fields = {
                block: (block.modulation + projection).chunk(6, dim=1)
                for block in self.engine.action.blocks
            }
            self.value = dict(embedding=embedding, projection=projection, fields=fields)
            self.key = key
            self.primes += 1
        previous, self.active = self.active, self.value
        try:
            yield
        finally:
            self.active = previous

    def close(self):
        action = self.engine.action
        action.time_embedding.forward = self.embedding
        action.time_projection.forward = self.projection
        self.engine = self.key = self.value = self.active = None
