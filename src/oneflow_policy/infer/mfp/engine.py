"""mfp model-specific inference engine factory."""

import torch
from oneflow_policy.infer.common.execution import BranchEngine, Operator
from oneflow_policy.infer.common.projections import _replica


def mfp_engine(flow_map, devices, *, mode="cuda_graph"):
    primary = torch.device(devices[0])

    def factory(device):
        model = _replica(flow_map, device, primary)
        if mode == "model_fused":
            from oneflow_policy.infer.mfp.ops import MFPVelocity

            operator = MFPVelocity(model)

        def forward(actions, times, conditioning):
            if mode == "model_fused":
                return operator(actions, times, conditioning)
            return model.get_velocity(times, actions, conditioning)

        return Operator(forward, (model,))

    engine = BranchEngine(
        factory,
        devices,
        shard=("actions", "times", "conditioning"),
        mode="cuda_graph" if mode == "model_fused" else mode,
    )
    engine.operator_design = dict(
        mode=mode,
        model=type(flow_map.net).__name__ if hasattr(flow_map, "net") else "fixture",
        hidden_width=getattr(getattr(flow_map, "net", None), "emb_dim", None),
        fusion="MFP LayerNorm/GELU, GELU/LayerNorm, shared s=t embedding, unused scalar-head elimination"
        if mode == "model_fused"
        else None,
    )
    return engine
