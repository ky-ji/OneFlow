"""Reproducible warm N sweep through Infer, usable from an installed wheel.

A factory receives (steps, options) and returns a BenchmarkCase. Checkpoint and
input paths are explicit factory options. Loading/compilation/capture is excluded.
"""

import argparse
from dataclasses import dataclass
import hashlib
from importlib import import_module
import json
import math
from pathlib import Path
import statistics
import time


@dataclass
class BenchmarkCase:
    infer: object
    request: object
    reset: object
    metadata: dict
    close: object = None
    validate: object = None


def sweep(
    factory,
    *,
    steps=(4, 8, 10, 20),
    options=None,
    warmup=48,
    samples=120,
    synchronize=None,
    clock=time.perf_counter,
    require_validation=False,
    on_result=None,
    guard=None,
):
    if warmup < 1 or samples < 1 or not steps or any(type(n) is not int or n < 1 for n in steps):
        raise ValueError("Positive steps, warmup and sample counts are required")
    if synchronize is None:
        import torch

        synchronize = torch.cuda.synchronize
    records = []
    for n in steps:
        if guard is not None:
            guard()
        case = factory(n, options or {})
        if not isinstance(case, BenchmarkCase):
            raise TypeError("Factory must return BenchmarkCase")
        try:
            if not case.infer.accelerated:
                raise ValueError("N sweep requires an accelerated Infer owner")
            config = getattr(case.infer.sampler, "config", None)
            actual_steps = getattr(config, "steps", getattr(case.infer.sampler, "steps", None))
            if actual_steps != n:
                raise ValueError(f"Factory configured N{actual_steps}, requested N{n}")
            validation = case.validate() if case.validate is not None else {"status": "not_run"}
            if not isinstance(validation, dict) or validation.get("status") not in (
                "passed",
                "not_run",
            ):
                raise ValueError("Correctness validation failed or returned an invalid report")
            if require_validation and validation["status"] != "passed":
                raise ValueError("This sweep requires a passed correctness validation")
            if not case.infer.accelerated:
                raise ValueError(
                    "Validation left Infer in native mode; refusing to time it as accelerated"
                )
            case.reset()
            for _ in range(warmup):
                case.request()
            synchronize()
            elapsed = []
            for index in range(samples):
                if guard is not None and index % 10 == 0:
                    guard()
                synchronize()
                begin = clock()
                case.request()
                synchronize()
                elapsed.append((clock() - begin) * 1000)
            if guard is not None:
                guard()
            ordered = sorted(elapsed)
            records.append(
                dict(
                    steps=n,
                    warmup=warmup,
                    samples_ms=elapsed,
                    median_ms=statistics.median(elapsed),
                    p95_ms=ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)],
                    execution=case.infer.describe(),
                    metadata=case.metadata,
                    correctness=validation,
                )
            )
            if on_result is not None:
                on_result(records[-1])
        finally:
            try:
                case.infer.close()
            finally:
                try:
                    if case.close is not None:
                        case.close()
                finally:
                    del case
                    import gc

                    gc.collect()
    return records


def exclusive_gpu_guard():
    """Reject foreign compute contexts on the actual visible CUDA device."""
    import os
    import subprocess
    import torch

    uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
    uuid = uuid.removeprefix("GPU-")
    owner_pid = os.getpid()

    def check():
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
            text=True,
        ).splitlines()
        foreign = [
            row
            for row in rows
            if row.split(",")[0].strip().removeprefix("GPU-") == uuid
            and row.split(",")[1].strip() != str(owner_pid)
        ]
        if foreign:
            raise RuntimeError(f"Exclusive GPU timing rejected: foreign contexts {foreign}")

    check()
    return check


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factory", default="oneflow_policy.infer.fastwam.replay:create_case")
    parser.add_argument("--options", type=Path, required=True, help="Factory options JSON")
    parser.add_argument("--steps", nargs="+", type=int, default=[4, 8, 10, 20])
    parser.add_argument("--warmup", type=int, default=48)
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--require-validation", action="store_true")
    parser.add_argument("--require-exclusive", action="store_true")
    args = parser.parse_args(argv)
    args.options = args.options.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    raw = args.options.read_bytes()
    options = json.loads(raw)
    if not isinstance(options, dict):
        parser.error("Factory options must be a JSON object")
    if args.output.exists():
        parser.error("Use a new output file")
    if args.warmup < 1 or args.samples < 1 or not args.steps or min(args.steps) < 1:
        parser.error("Positive steps, warmup and samples required")
    report = dict(
        schema_version=1,
        factory=args.factory,
        steps=args.steps,
        options_sha256=hashlib.sha256(raw).hexdigest(),
        options=options,
        require_validation=args.require_validation,
        require_exclusive=args.require_exclusive,
        results=[],
        completed=False,
        status="not_run",
    )
    if args.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    module, attribute = args.factory.split(":", 1)
    factory = getattr(import_module(module), attribute)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Explicit replay options own construction. Adapter environment hooks must
    # not create a second Infer before the factory attaches its owner.
    import os
    from oneflow_policy.infer.config import ENVIRONMENT_KEYS

    environment = {key: os.environ.pop(key, None) for key in ENVIRONMENT_KEYS}
    try:
        import torch

        report.update(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            timing="serialized request with end synchronization",
        )
        from oneflow_policy import package_info

        report["package"] = package_info()

        def save_result(result):
            report["results"].append(result)
            args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")

        sweep(
            factory,
            steps=args.steps,
            options=options,
            warmup=args.warmup,
            samples=args.samples,
            require_validation=args.require_validation,
            on_result=save_result,
            guard=exclusive_gpu_guard() if args.require_exclusive else None,
        )
        report.update(completed=True, status="timed")
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        try:
            args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
        finally:
            for key, value in environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    return 0


if __name__ == "__main__":
    # Factories import BenchmarkCase from this canonical module. Calling the
    # canonical entry point avoids two class identities under python -m.
    from oneflow_policy.infer.benchmark import main as entrypoint

    raise SystemExit(entrypoint())
