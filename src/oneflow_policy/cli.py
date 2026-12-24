"""Lightweight CLI for inspecting OneFlow capabilities, validating configs, and benchmarking."""

import argparse
import json
import sys

from oneflow_policy import package_info
from oneflow_policy.backends.registry import CAPABILITIES
from oneflow_policy.config import load_config
from oneflow_policy.infer.capabilities import capabilities


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Dispatch ``oneflow-policy benchmark ...`` directly so flags like ``--factory``
    # are parsed by the benchmark sub-CLI without requiring a ``--`` separator.
    if raw_argv and raw_argv[0] == "benchmark":
        from oneflow_policy.infer.benchmark import main as bench_main

        rest = raw_argv[1:]
        if rest and rest[0] == "--":
            rest = rest[1:]
        return bench_main(rest)

    parser = argparse.ArgumentParser(
        prog="oneflow-policy",
        description="OneFlow: Parallelizing Flows for One-Pass Action Generation",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Print package version and supported model families")

    cap = sub.add_parser("capabilities", help="Show OneFlow+ execution engine contracts")
    cap.add_argument("--backend", choices=sorted(CAPABILITIES), default=None)

    validate = sub.add_parser("validate-config", help="Validate a sampling configuration file")
    validate.add_argument("--config", required=True)

    sub.add_parser(
        "benchmark",
        help="Run warm latency and correctness sweeps via oneflow_policy.infer.benchmark",
    )

    args = parser.parse_args(raw_argv)
    try:
        if args.command == "info":
            payload = {
                **package_info(),
                "backends": {name: info["paper_defaults"] for name, info in CAPABILITIES.items()},
            }
            print(json.dumps(payload, indent=2))
            return 0
        if args.command == "capabilities":
            print(json.dumps(capabilities(args.backend), indent=2))
            return 0
        if args.command == "validate-config":
            print(json.dumps(load_config(args.config), indent=2))
            return 0
    except Exception as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
