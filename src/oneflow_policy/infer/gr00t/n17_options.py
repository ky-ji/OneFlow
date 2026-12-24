"""Per-owner GR00T N1.7 execution engine options."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class N17Options:
    direct_replay: bool = True
    small_attention: bool = False
    inductor_adaln: bool = True
    sdpa_backend: str = "default"
    gemm_backends: str = "ATEN"
    packed_cross_kv: bool = False
    packed_backbone: bool = False
    input_transfer: bool = True
    processor_metadata: bool = False
    gpu_pixels: bool = False
    pixel_bf16: bool = False
    fast_images: bool = False
    fast_collator: bool = False
    queued_commit: bool = False
    cpu_action: bool = False
    borrow_outputs: bool = False
    compile_sampler: bool = False
    broadcast_context: bool = False

    @classmethod
    def accepted(cls, **overrides):
        """Accepted BF16 compact-DiT profile for serial native CPU policy calls.

        Requires model_deep_tuned, the alternate vision-language DiT and policy
        preprocessing. Warm action_pred is returned on CPU; GPU consumers may
        explicitly override cpu_action=False. Checkpoint/solver precision stays
        unchanged. Runtime workspace/CPU settings belong to the caller.
        """
        return cls(
            **(
                dict(
                    small_attention=True,
                    sdpa_backend="cudnn",
                    packed_cross_kv=True,
                    packed_backbone=True,
                    processor_metadata=True,
                    gpu_pixels=True,
                    pixel_bf16=True,
                    fast_images=True,
                    fast_collator=True,
                    queued_commit=True,
                    cpu_action=True,
                    borrow_outputs=True,
                    compile_sampler=True,
                    broadcast_context=True,
                )
                | overrides
            )
        )

    def __post_init__(self):
        from dataclasses import fields

        for field in fields(self):
            if field.type is bool and type(getattr(self, field.name)) is not bool:
                raise ValueError(f"N1.7 {field.name} must be boolean")
        if self.gemm_backends not in ("ATEN", "TRITON", "ATEN,TRITON"):
            raise ValueError("Unsupported N1.7 GEMM backend selection")
        if self.pixel_bf16 and not self.gpu_pixels:
            raise ValueError("pixel_bf16 requires gpu_pixels")
        if self.sdpa_backend not in ("default", "cudnn"):
            raise ValueError("N1.7 sdpa_backend must be default or cudnn")


_current = ContextVar("oneflow_n17_options", default=None)


def current_options():
    explicit = _current.get()
    if explicit is not None:
        return explicit
    return N17Options(
        direct_replay=os.environ.get("ONEFLOW_N17_DIRECT_REPLAY") == "1",
        small_attention=os.environ.get("ONEFLOW_N17_SMALL_ATTENTION") == "1",
        inductor_adaln=os.environ.get("ONEFLOW_N17_INDUCTOR_ADALN") == "1",
        sdpa_backend=os.environ.get("ONEFLOW_N17_SDPA_BACKEND", "default"),
        gemm_backends=os.environ.get("ONEFLOW_N17_GEMM_BACKENDS") or "ATEN",
    )


@contextmanager
def option_scope(options):
    token = _current.set(options)
    try:
        yield
    finally:
        _current.reset(token)
