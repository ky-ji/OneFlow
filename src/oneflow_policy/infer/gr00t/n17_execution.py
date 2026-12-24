"""N1.7 compatibility wrapper for the shared RNG-isolated CUDA executor."""

from oneflow_policy.infer.gr00t.n17_options import current_options

from oneflow_policy.infer.common.pure import PureGraphForward


class N17GraphForward(PureGraphForward):
    def __init__(self, forward, *, pool=None):
        super().__init__(
            forward,
            pool=pool,
            direct_replay=current_options().direct_replay,
        )
