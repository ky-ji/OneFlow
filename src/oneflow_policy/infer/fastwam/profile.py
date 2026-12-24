"""Hardware policy, separate from sampling semantics and numerical contracts."""

from dataclasses import dataclass, asdict
import json
from importlib.resources import files


@dataclass(frozen=True)
class HardwareProfile:
    name: str = "portable"
    following_norm: bool = False
    image_attention: bool = False
    prefix_key_tile: int = 64

    def record(self):
        return asdict(self)


def hardware_profile(device):
    import torch

    if torch.device(device).type != "cuda":
        return HardwareProfile()
    properties = torch.cuda.get_device_properties(device)
    plans = json.loads(files("oneflow_policy.infer.fastwam").joinpath("hardware.json").read_text())
    for plan in plans["profiles"]:
        if [properties.major, properties.minor] == plan[
            "capability"
        ] and properties.multi_processor_count >= plan["minimum_sms"]:
            return HardwareProfile(**plan["operators"])
    return HardwareProfile()
