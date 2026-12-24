"""Request-local graph replay and ordered multi-GPU denoising branches.

Operators remain native model forwards. This executor never changes a sampler,
schedule, precision, RNG or history. All tensor inputs are refreshed on replay.
"""

from dataclasses import dataclass
import threading

import torch
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten


def partition(rows, workers):
    """Contiguous, balanced, nonempty slices in the original stage order."""
    if type(rows) is not int or rows < 1 or type(workers) is not int or workers < 1:
        raise ValueError("rows and workers must be positive integers")
    workers = min(rows, workers)
    size, extra = divmod(rows, workers)
    result, start = [], 0
    for index in range(workers):
        stop = start + size + (index < extra)
        result.append(slice(start, stop))
        start = stop
    return result


def _signature(tree):
    leaves, spec = tree_flatten(tree)
    return _flat_signature(leaves, spec)


def _flat_signature(leaves, spec):
    values = []
    for value in leaves:
        if isinstance(value, torch.Tensor):
            values.append((tuple(value.shape), tuple(value.stride()), value.dtype, value.device))
        elif value is None or type(value) in (bool, int, float, str):
            values.append((type(value), value))
        else:
            raise TypeError(f"Unsupported graph input: {type(value).__name__}")
    return spec, tuple(values)


class GraphForward:
    """One bounded CUDA graph; input changes recapture, values always copy."""

    def __init__(self, forward, *, pool=None, generators=(), batch_copy=False):
        self.forward = forward
        self.pool = pool
        self.generators = tuple(generators)
        self.batch_copy = batch_copy
        self.captures = self.replays = 0
        self.clear()

    def clear(self):
        self.graph = self.inputs = self.outputs = self.signature = None
        self.output_leaves = self.output_spec = None

    @torch.inference_mode(False)
    @torch.no_grad()
    def __call__(self, **kwargs):
        # Own normal, mutable buffers even when the caller uses inference_mode.
        # CUDA graph RNG state must also keep a consistent tensor mode.
        leaves, spec = tree_flatten(kwargs)
        signature = _flat_signature(leaves, spec)
        devices = {x.device for x in leaves if isinstance(x, torch.Tensor)}
        if len(devices) != 1 or next(iter(devices)).type != "cuda":
            raise ValueError("Graph inputs must reside on one CUDA device")
        if signature != self.signature:
            self.clear()
            self.inputs = [x.clone() if isinstance(x, torch.Tensor) else x for x in leaves]
            static = tree_unflatten(self.inputs, spec)
            device = next(iter(devices))
            current = torch.cuda.current_stream(device)
            warm = torch.cuda.Stream(device=device)
            warm.wait_stream(current)
            rng_states = [g.get_state() for g in self.generators]
            try:
                with torch.cuda.stream(warm):
                    for _ in range(3):
                        self.forward(**static)
                current.wait_stream(warm)
                # Capture only the native pure forward, never history or auditing.
                graph = torch.cuda.CUDAGraph()
                for generator in self.generators:
                    graph.register_generator_state(generator)
                with torch.cuda.graph(graph, stream=warm, pool=self.pool):
                    outputs = self.forward(**static)
                current.wait_stream(warm)
            finally:
                for generator, state in zip(self.generators, rng_states):
                    generator.set_state(state)
            self.graph, self.outputs, self.signature = graph, outputs, signature
            self.output_leaves, self.output_spec = tree_flatten(outputs)
            self.captures += 1
        pairs = [
            (destination, source)
            for destination, source in zip(self.inputs, leaves)
            if isinstance(source, torch.Tensor)
        ]
        if self.batch_copy:
            torch._foreach_copy_([p[0] for p in pairs], [p[1] for p in pairs])
        else:
            for destination, source in pairs:
                destination.copy_(source)
        self.graph.replay()
        self.replays += 1
        # Caller-owned outputs survive subsequent replays.
        return tree_unflatten(
            [x.clone() if isinstance(x, torch.Tensor) else x for x in self.output_leaves],
            self.output_spec,
        )


@dataclass
class Operator:
    forward: object
    modules: tuple = ()


def _module_signature(modules):
    return tuple(
        (
            id(module),
            module.training,
            tuple(
                (id(x), x._version, x.device, x.dtype, tuple(x.shape))
                for x in (*module.parameters(recurse=False), *module.buffers(recurse=False))
            ),
        )
        for root in modules
        for module in root.modules()
    )


class PromptCache:
    """One immutable text result, invalidated by prompt/tokenizer/model changes."""

    def __init__(self, forward, modules):
        self.forward, self.modules = forward, tuple(modules)
        self.lock = threading.RLock()
        self.hits = self.misses = 0
        self.clear()

    def clear(self):
        self.key = self.guard = self.output = None

    @torch.no_grad()
    def __call__(self, prompt, *, identity=None):
        with self.lock:
            if isinstance(prompt, str):
                key = prompt, identity
            elif isinstance(prompt, (tuple, list)) and all(isinstance(x, str) for x in prompt):
                key = tuple(prompt), identity
            else:
                raise ValueError("Text cache expects a string or sequence of strings")
            if any(m.training for root in self.modules for m in root.modules()):
                raise ValueError("Text cache requires eval mode")
            guard = _module_signature(self.modules)
            if self.key != key or guard != self.guard:
                output = self.forward(prompt)
                # Commit only after a successful native encoding.
                self.output, self.guard, self.key = output, guard, key
                self.misses += 1
            else:
                self.hits += 1
            return tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, self.output)


class BranchEngine:
    """Dispatch stage rows across local GPUs and gather on the first device.

    Every name in ``shard`` is a tree whose tensor leaves have leading batch axis.
    Other arguments are broadcast, including per-request K/V and schedules. Model
    replicas are immutable: changing their weights or training state requires a new
    engine, preventing stale replica/graph results. Calls are serialized because
    graph buffers are shared. CPU eager mode is available for contract tests.
    """

    def __init__(self, factory, devices, *, shard, mode="cuda_graph"):
        if mode not in ("eager", "cuda_graph"):
            raise ValueError("mode must be eager or cuda_graph")
        self.devices = tuple(torch.device(d) for d in devices)
        if not self.devices or len(set(self.devices)) != len(self.devices):
            raise ValueError("Provide distinct execution devices")
        if any(d.type == "cuda" and d.index is None for d in self.devices):
            raise ValueError("CUDA devices need explicit local indices")
        if any(d.type != "cuda" for d in self.devices) and (
            len(self.devices) != 1 or mode != "eager" or self.devices[0].type != "cpu"
        ):
            raise ValueError("Multiple devices and graphs require CUDA")
        self.mode, self.shard = mode, tuple(shard)
        if not self.shard or len(set(self.shard)) != len(self.shard):
            raise ValueError("Provide distinct sharded argument names")
        self.operators = [factory(d) for d in self.devices]
        if any(not isinstance(op, Operator) for op in self.operators):
            raise TypeError("Operator factory must return Operator")
        if any(m.training for op in self.operators for root in op.modules for m in root.modules()):
            raise ValueError("Inference operators must be in eval mode")
        self.guards = [_module_signature(op.modules) for op in self.operators]
        self.runners = [
            GraphForward(op.forward) if mode == "cuda_graph" else op.forward
            for op in self.operators
        ]
        self.streams = [
            torch.cuda.Stream(device=d) if d.type == "cuda" else None for d in self.devices
        ]
        self.lock = threading.RLock()
        self.closed = False
        self.on_close = None
        self.last_stats = {}

    def _check(self, kwargs):
        if self.closed:
            raise RuntimeError("Engine is closed")
        for op, guard in zip(self.operators, self.guards):
            if _module_signature(op.modules) != guard:
                raise RuntimeError("Model changed; rebuild the engine and its replicas")
        counts = set()
        for key in self.shard:
            if key not in kwargs:
                raise ValueError(f"Missing sharded argument {key}")
            leaves, _ = tree_flatten(kwargs[key])
            for value in leaves:
                if isinstance(value, torch.Tensor):
                    if not value.ndim:
                        raise ValueError(f"Sharded {key} must have a leading batch axis")
                    counts.add(len(value))
        if len(counts) != 1 or next(iter(counts)) < 1:
            raise ValueError("Sharded tensors must have the same nonempty leading batch")
        for value in tree_flatten(kwargs)[0]:
            if isinstance(value, torch.Tensor) and value.device != self.devices[0]:
                raise ValueError("Input tensors must be on the primary execution device")
        _signature(kwargs)
        return next(iter(counts))

    def _local(self, kwargs, section, device):
        def transfer(value):
            return (
                value.to(device=device, non_blocking=True)
                if isinstance(value, torch.Tensor)
                else value
            )

        return {
            key: tree_map(
                transfer,
                tree_map(lambda x: x[section] if isinstance(x, torch.Tensor) else x, value)
                if key in self.shard
                else value,
            )
            for key, value in kwargs.items()
        }

    @torch.no_grad()
    def __call__(self, **kwargs):
        with self.lock:
            rows = self._check(kwargs)
            sections = partition(rows, len(self.devices))
            if self.devices[0].type == "cpu":
                return self.runners[0](**kwargs)
            primary = torch.cuda.current_stream(self.devices[0])
            ready = torch.cuda.Event()
            ready.record(primary)
            outputs, events, local_inputs = [], [], []
            for device, stream, runner, section in zip(
                self.devices, self.streams, self.runners, sections
            ):
                with torch.cuda.device(device), torch.cuda.stream(stream):
                    stream.wait_event(ready)
                    local = self._local(kwargs, section, device)
                    local_inputs.append(local)
                    outputs.append(runner(**local))
                    done = torch.cuda.Event()
                    done.record(stream)
                    events.append(done)
            # Cross-device waits include model execution and its scatter copies.
            with torch.cuda.device(self.devices[0]), torch.cuda.stream(primary):
                gathered = []
                for output, event in zip(outputs, events):
                    primary.wait_event(event)
                    gathered.append(
                        tree_map(
                            lambda x: (
                                x.to(self.devices[0], non_blocking=True)
                                if isinstance(x, torch.Tensor)
                                else x
                            ),
                            output,
                        )
                    )
                flattened = [tree_flatten(x) for x in gathered]
                spec = flattened[0][1]
                if any(item[1] != spec for item in flattened):
                    raise ValueError("Replica output structures disagree")
                result = []
                for values in zip(*(item[0] for item in flattened)):
                    if not all(isinstance(x, torch.Tensor) and x.ndim for x in values):
                        raise ValueError("Branch outputs must be batched tensor trees")
                    if any(len(x) != s.stop - s.start for x, s in zip(values, sections)):
                        raise ValueError("Replica output batch differs from its input shard")
                    for x in values:
                        x.record_stream(primary)
                    result.append(torch.cat(values, dim=0))
            # Eager copies can be freed after return; register stream lifetimes.
            for local, stream in zip(local_inputs, self.streams):
                for value in tree_flatten(local)[0]:
                    if isinstance(value, torch.Tensor):
                        value.record_stream(stream)
            self.last_stats = dict(
                mode=self.mode,
                rows=rows,
                devices_used=len(sections),
                shard_rows=[s.stop - s.start for s in sections],
                captures=sum(r.captures for r in self.runners if isinstance(r, GraphForward)),
            )
            return tree_unflatten(result, spec)

    def close(self):
        with self.lock:
            for device in self.devices:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            for runner in self.runners:
                if isinstance(runner, GraphForward):
                    runner.clear()
            self.runners.clear()
            self.operators.clear()
            self.closed = True
            if self.on_close is not None:
                self.on_close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
