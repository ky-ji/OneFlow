"""CPU-only native metadata checks; no weights are copied or read on GPU."""

from functools import lru_cache
import os
from pathlib import Path
import re

import torch


@lru_cache(maxsize=2)
def compiled_guard(*, watch=False):
    from torch.utils.cpp_extension import load

    version = re.sub(r"[^a-zA-Z0-9_]", "_", torch.__version__)
    directory = (
        Path(os.environ.get("ONEFLOW_CPP_CACHE_DIR", Path.home() / ".cache/oneflow-policy/cpp"))
        / version
    )
    name = "oneflow_native_metadata_guard" + ("_watch_v1" if watch else "")
    directory = directory / name
    directory.mkdir(parents=True, exist_ok=True)
    extension = load(
        name=name,
        sources=[str(Path(__file__).with_name("native_guard.cpp"))],
        build_directory=str(directory),
        with_cuda=False,
        extra_cflags=["-O3"] + (["-DONEFLOW_DICT_WATCH=1"] if watch else []),
        verbose=False,
    )
    return extension.NativeMetadataGuard
