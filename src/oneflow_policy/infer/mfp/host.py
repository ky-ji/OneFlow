"""Native FP32 min/max and rot6d CPU action decoding without tensor dispatch."""

from functools import lru_cache
from pathlib import Path
import os


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load

    root = (
        Path(os.environ.get("ONEFLOW_CPP_CACHE_DIR", Path.home() / ".cache/oneflow-policy/cpp"))
        / "mfp-host"
    )
    root.mkdir(parents=True, exist_ok=True)
    return load(
        name="oneflow_policy_mfp_host",
        sources=[str(Path(__file__).with_suffix(".cpp"))],
        build_directory=str(root),
        with_cuda=False,
        extra_cflags=["-O3", "-ffp-contract=off"],
    )


def decoder():
    return extension().decode
