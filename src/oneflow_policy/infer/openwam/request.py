"""Request-scoped finite validation, flushed inside the sampler transaction."""

from contextvars import ContextVar
from functools import wraps
from types import MethodType

import torch

from oneflow_policy.core.state import require_finite


class RequestChecks:
    def __init__(self, *, fused=False):
        self.fused, self.closed = fused, False
        self.scope = ContextVar("openwam_request_checks", default=None)
        self.inputs = self.outputs = self.fused_launches = self.predicates = 0

    def flags(self, tensors):
        if (
            self.fused
            and 0 < len(tensors) <= 3
            and all(x.is_cuda and x.is_contiguous() for x in tensors)
            and len({x.device for x in tensors}) == 1
        ):
            from oneflow_policy.infer.openwam.request_kernels import finite_flags

            self.fused_launches += 1
            return [finite_flags(tensors)]
        return [torch.isfinite(x).all().reshape(1) for x in tensors]

    def input(self, *tensors):
        scope = self.scope.get()
        if scope is None:
            return require_finite(*tensors)
        if scope["flags"] is not None:
            raise RuntimeError("Duplicate request entry validation")
        scope["flags"] = self.flags(tensors)
        self.inputs += 1

    def predicate(self, flag, message):
        """Flush an exact predicate before the original sample can commit."""
        scope = self.scope.get()
        if scope is None or scope["flags"] is None:
            if not bool(flag):
                raise ValueError(message)
            return
        if not isinstance(flag, torch.Tensor) or flag.dtype != torch.bool or flag.numel() != 1:
            raise ValueError("Request predicate must be one Boolean tensor")
        scope["flags"].append(flag.reshape(1))
        self.predicates += 1

    def output(self, *tensors):
        scope = self.scope.get()
        if scope is None:
            return require_finite(*tensors)
        if scope["flags"] is None:
            raise RuntimeError("Request exit without entry validation")
        groups = {}
        for flag in scope["flags"] + self.flags(tensors):
            groups.setdefault(flag.device, []).append(flag)
        self.outputs += 1
        scope["finished"] = True
        if any(not bool(torch.cat(flags).all()) for flags in groups.values()):
            raise ValueError(
                "Nonfinite sampler input or model output, or inconsistent first-frame boundary; "
                "state not committed"
            )

    def wrap(self, native):
        # This exact backend method only adds torch.no_grad. Preserve arbitrary
        # user wrappers, and skip the redundant context only when grad is off.
        from oneflow_policy.backends.openwam import OneFlowDenoiser

        plain = native
        if getattr(native, "__func__", None) is OneFlowDenoiser.sample:
            plain = MethodType(OneFlowDenoiser.sample.__wrapped__, native.__self__)

        @wraps(native)
        def request(*args, **kwargs):
            if self.closed:
                raise RuntimeError("OpenWAM request checks are closed")
            scope = dict(flags=None, finished=False)
            token = self.scope.set(scope)
            try:
                result = (native if torch.is_grad_enabled() else plain)(*args, **kwargs)
                if not scope["finished"]:
                    raise RuntimeError("Sampler did not flush request validation")
                return result
            finally:
                self.scope.reset(token)

        return request

    def close(self):
        self.closed = True


def inference_request(native):
    """Scope inference dispatch to native CPU-action generation, restoring callers."""

    @wraps(native)
    def generate(*args, **kwargs):
        if torch.is_inference_mode_enabled():
            return native(*args, **kwargs)
        with torch.inference_mode():
            return native(*args, **kwargs)

    return generate
