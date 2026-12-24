"""Mathematical core of OneFlow: rolling state, streaming alignment, and parallel reconstruction."""

from oneflow_policy.core.alignment import accumulation_dtype, align_trajectory, couple_noise
from oneflow_policy.core.scan import AffineScan, euler_prefix
from oneflow_policy.core.state import (
    ActionState,
    collect_finite_checks,
    require_finite,
    tensor_signature,
)

__all__ = [
    "ActionState",
    "AffineScan",
    "accumulation_dtype",
    "align_trajectory",
    "collect_finite_checks",
    "couple_noise",
    "euler_prefix",
    "require_finite",
    "tensor_signature",
]
