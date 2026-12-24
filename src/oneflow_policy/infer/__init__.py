"""One inference interface; native execution does not import accelerator kernels."""

from oneflow_policy.infer.engine import Infer, attach_from_environment
from oneflow_policy.infer.capabilities import capabilities

__all__ = [
    "Infer",
    "attach_from_environment",
    "capabilities",
    "FastWAMOptions",
    "OpenWAMOptions",
    "N17Options",
    "XiaomiOptions",
]


def __getattr__(name):
    from importlib import import_module

    modules = {
        "FastWAMOptions": "fastwam.fixed",
        "OpenWAMOptions": "openwam.options",
        "N17Options": "gr00t.n17_options",
        "XiaomiOptions": "xiaomi.engine",
    }
    if name not in modules:
        raise AttributeError(name)
    return getattr(import_module("oneflow_policy.infer." + modules[name]), name)
