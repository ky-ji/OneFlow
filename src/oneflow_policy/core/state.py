"""Small explicit state and shape validation; no model or random source."""

from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
import torch


@dataclass
class ActionState:
    trajectory: torch.Tensor
    valid: torch.Tensor
    signature: tuple


def tensor_signature(tensor):
    return (tuple(tensor.shape), tensor.dtype, tensor.device)


_finite_checks = ContextVar("oneflow_finite_checks", default=None)


@contextmanager
def collect_finite_checks():
    """Defer host reads during graph capture; caller must check before commit."""
    checks = []
    token = _finite_checks.set(checks)
    try:
        yield checks
    finally:
        _finite_checks.reset(token)


def require_finite(*tensors):
    checks = _finite_checks.get()
    if checks is not None:
        checks.extend(torch.isfinite(x).all() for x in tensors)
        return
    if any(not bool(torch.isfinite(x).all()) for x in tensors):
        raise ValueError("Nonfinite sampler input or model output; state not committed")
