"""Public owner for Xiaomi's existing native adapter and pipeline operators."""

from dataclasses import dataclass


@dataclass(frozen=True)
class XiaomiOptions:
    packed: bool = False
    linear_patch: bool = False
    gemm_backends: str = "ATEN"
    attention: object = None

    def __post_init__(self):
        if type(self.packed) is not bool or type(self.linear_patch) is not bool:
            raise ValueError("Xiaomi packed and linear_patch must be boolean")
        if self.gemm_backends not in ("ATEN", "TRITON", "ATEN,TRITON"):
            raise ValueError("Unsupported Xiaomi GEMM backend selection")
        if self.attention not in (None, "default", "cudnn") and not callable(self.attention):
            raise ValueError("Xiaomi attention must be default, cudnn or a callable")


def create_xiaomi_engine(model, sampler, *, mode, options=None):
    from oneflow_policy.infer.xiaomi.operators import OperatorAdapter
    from oneflow_policy.infer.xiaomi.pipeline import PipelineAdapter

    options = options or XiaomiOptions()
    if not isinstance(options, XiaomiOptions):
        raise TypeError("Xiaomi options must be XiaomiOptions")
    attention = options.attention
    if attention == "cudnn":
        from oneflow_policy.infer.common.attention import cudnn_attention

        attention = cudnn_attention
    elif attention == "default":
        attention = None
    if mode != "model_deep_tuned" and (attention is not None or options.gemm_backends != "ATEN"):
        raise ValueError("Attention/GEMM compilation options require model_deep_tuned")
    adapter = OperatorAdapter if mode == "cuda_graph" else PipelineAdapter

    class OwnedAdapter(adapter):
        def close(self):
            self.backbone.executor = None
            self.velocity_engine.executor = None
            if hasattr(self, "pipeline"):
                self.pipeline = None

    engine = OwnedAdapter(
        model,
        sampler.config,
        sampler=sampler,
        compile=mode == "model_deep_tuned",
        packed=options.packed,
        linear_patch=options.linear_patch,
        attention=attention,
        gemm_backends=options.gemm_backends,
    )
    engine.options = options
    return engine
