"""Keep compiler/setup random draws outside the model sampling stream."""

import gc

import torch
from torch.utils._pytree import tree_flatten, tree_map

from oneflow_policy.infer.common.execution import GraphForward, _signature


class PureGraphForward(GraphForward):
    def __init__(self, forward, *, pool=None, direct_replay=False):
        super().__init__(forward, pool=pool)
        self.direct_replay = direct_replay

    def __call__(self, **kwargs):
        if self.direct_replay and _signature(kwargs) == self.signature:
            # Setup always constructs normal CUDA graph bookkeeping tensors.
            # Pure, RNG-free hot graphs can replay in the caller's inference
            # context; only their public outputs acquire that context's type.
            with torch.no_grad():
                return self._replay(kwargs)
        return self._normal_call(**kwargs)

    @torch.inference_mode(False)
    @torch.no_grad()
    def _normal_call(self, **kwargs):
        # CUDA's shared graph RNG-offset bookkeeping must remain a normal tensor
        # when callers alternate inference_mode and no_grad between requests.
        # The base executor still disables autograd for every model invocation.
        if _signature(kwargs) != self.signature:
            devices = {
                x.device
                for x in tree_flatten(kwargs)[0]
                if isinstance(x, torch.Tensor) and x.device.type == "cuda"
            }
            # Lazy compiler/autotuner setup can use random temporary tensors.
            # Pure eval forwards contain no sampling; sampling stays outside.
            # Cyclic collection can finalize a Triton kernel and unload its CUDA
            # module during capture. Protect setup/capture only, restoring the
            # caller's GC state even when setup fails; hot replay is unaffected.
            gc_enabled = gc.isenabled()
            gc.disable()
            try:
                with torch.random.fork_rng(devices=list(devices)):
                    return super().__call__(**kwargs)
            finally:
                if gc_enabled:
                    gc.enable()
        # The matching signature has already checked all tensor devices and
        # layouts. Avoid repeating the generic executor's validation on replay.
        return self._replay(kwargs)

    def borrow(self, **kwargs):
        """Private serial consumer must copy outputs before the next replay."""
        if self.direct_replay and _signature(kwargs) == self.signature:
            with torch.no_grad():
                return self._replay(kwargs, owned=False)
        self(**kwargs)
        return self.outputs

    def _replay(self, kwargs, *, owned=True):
        for destination, source in zip(self.inputs, tree_flatten(kwargs)[0]):
            if isinstance(source, torch.Tensor):
                destination.copy_(source)
        self.graph.replay()
        self.replays += 1
        return (
            tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, self.outputs)
            if owned
            else self.outputs
        )
