"""Command-line interface."""

from __future__ import annotations

import argparse
import json

from empirica.pipeline import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(prog="empirica")
    subparsers = parser.add_subparsers(dest="command", required=True)
    benchmark = subparsers.add_parser("benchmark", help="run the synthetic failure benchmark")
    benchmark.add_argument("--seed", type=int, default=7)
    benchmark.add_argument("--rows", type=int, default=12_000)
    benchmark.add_argument("--output", default="artifacts/benchmark-report.json")
    args = parser.parse_args()

    if args.command == "benchmark":
        from pathlib import Path
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        print(json.dumps(run_benchmark(args.rows, args.seed, args.output), indent=2))


if __name__ == "__main__":
    main()
