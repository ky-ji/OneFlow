"""OneFlow: Parallelizing Flows for One-Pass Action Generation.

Model backends and accelerator kernels are never imported eagerly at package
import time. Import the mathematical core from ``oneflow_policy.core``, the
generic sampler from ``oneflow_policy.samplers``, model adapters from
``oneflow_policy.backends``, and the OneFlow+ execution engine from
``oneflow_policy.infer``.
"""

from importlib import metadata
import platform

__version__ = "0.1.0"
__all__ = ["__version__", "package_info"]


def package_info():
    """Return lightweight package and runtime version metadata."""
    try:
        version = metadata.version("oneflow-policy")
    except metadata.PackageNotFoundError:
        version = __version__
    return {
        "name": "oneflow-policy",
        "package": "oneflow_policy",
        "version": version,
        "python": platform.python_version(),
    }
