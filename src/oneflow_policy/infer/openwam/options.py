"""Explicit OpenWAM execution options; no process environment switches."""

from dataclasses import dataclass


@dataclass(frozen=True)
class OpenWAMOptions:
    plan: str = "portable"
    refine_graph: bool | None = None
    gpu_pixels: bool = False
    early_vae: bool = False
    cutlass_include: str | None = None

    def __post_init__(self):
        if self.plan not in ("portable", "accepted", "accepted_v2"):
            raise ValueError("OpenWAM plan must be portable, accepted or accepted_v2")
        if self.cutlass_include is not None and not isinstance(self.cutlass_include, str):
            raise TypeError("cutlass_include must be a path string")
        if self.plan == "accepted_v2" and self.cutlass_include is None:
            raise ValueError("accepted_v2 requires CUTLASS 3.9.2 cutlass_include")
        if self.refine_graph is not None and type(self.refine_graph) is not bool:
            raise TypeError("refine_graph must be bool or None")
        for name in ("gpu_pixels", "early_vae"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be bool")
        if self.early_vae and not self.gpu_pixels:
            raise ValueError("early_vae requires gpu_pixels")
