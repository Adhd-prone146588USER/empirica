"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from empirica import __version__
from empirica.benchmark.generator import CaseConfig


def _plenty() -> CaseConfig:
    return CaseConfig()


def _scarce() -> CaseConfig:
    """A quarter of the labelled deployment data."""
    return CaseConfig(n_search=500, n_experiment=625, n_verify=625)


CASES = {"plenty": _plenty, "scarce": _scarce}


def _seeds(text: str) -> tuple[int, ...]:
    first, _, last = text.partition("-")
    return tuple(range(int(first), int(last or first) + 1))


def _investigate(a: argparse.Namespace) -> None:
    from empirica.benchmark import SCENARIOS, make_case
    from empirica.discovery import discover
    from empirica.investigation import EngineConfig, run_investigation, summarise
    from empirica.learner import errors, fit
    from empirica.repair import (
        REPAIRS,
        RepairContext,
        baseline,
        estimate_repairs,
        propose_repair,
        verify_repair,
    )

    scenario = next(s for s in SCENARIOS if s.name == a.scenario)
    env, _ = make_case(scenario, a.seed)  # sealed truth is dropped here
    config, d = EngineConfig(seed=a.seed), env.data
    model = fit(config.learner, d.x_train, d.y_train)
    findings = discover(env.search[0], errors(model, *env.search), d.x_deploy,
                        errors(model, d.x_deploy, d.y_deploy))
    confirmed = [f for f in findings if f.confirmed]
    if not confirmed:
        print("No slice with elevated error was confirmed. Nothing to investigate.")
        return
    where = confirmed[0].where
    print(f"Confirmed slice: {where.describe()} "
          f"(excess error {confirmed[0].confirm_lift:+.3f}, "
          f"adjusted p = {confirmed[0].p_adjusted:.2g})\nSimulating twins ...", flush=True)
    inv = run_investigation(env, where, config, withheld=scenario.withheld,
                            ledger_path=a.ledger, workers=a.workers)
    for r in inv.ledger.records:
        print(f"  [{r.sequence}] {r.interpretation}")
    print(summarise(inv))
    print(f"Ledger: {a.ledger} (head {inv.ledger.head[:16]})")
    ctx = RepairContext(d, where, config.learner, inv.suspect_feature)
    estimates = estimate_repairs(ctx)
    name = propose_repair(inv.conclusion, estimates)
    if name is None:
        print("Repair: none is both relevant to the conclusion and estimated to help.")
        return
    report = verify_repair(name, baseline(ctx), REPAIRS[name].build(ctx), *env.verification,
                           where)
    print(f"Repair {name}: {report.decision}. Slice error {report.target.error_before:.3f} -> "
          f"{report.target.error_after:.3f}; {'; '.join(report.reasons)}")


def _collect(a: argparse.Namespace) -> None:
    from empirica.benchmark.realdata import DATASETS, REAL_CASE, REAL_SCENARIOS, fetch
    from empirica.benchmark.study import BASE_SCENARIOS, StudyConfig, run_study

    case = CASES[a.labels]()
    scenarios = BASE_SCENARIOS
    path = None
    if a.track in DATASETS:
        path = str(fetch(a.track, Path(a.cache)))
        case = REAL_CASE
        scenarios = tuple(s for s in REAL_SCENARIOS if not s.withheld)
    elif a.track == "independent":
        from empirica.benchmark.independent import INDEPENDENT_SCENARIOS

        scenarios = tuple(s for s in INDEPENDENT_SCENARIOS if not s.withheld)
    config = StudyConfig(seeds=a.seeds, oracle_slice=a.oracle_slice, track=a.track,
                         data_path=path, case=case)
    run_study(config, a.output, a.workers, scenarios)


def _report(a: argparse.Namespace) -> None:
    from empirica.benchmark.report import write_report

    write_report(a.study, a.output, a.title)
    print(a.output.with_suffix(".md").read_text(encoding="utf-8"))


def _validity(a: argparse.Namespace) -> None:
    from empirica.benchmark.validity import run_validity

    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(run_validity(a.seeds, a.workers), indent=1))


def _discovery(a: argparse.Namespace) -> None:
    from empirica.benchmark.discovery_study import run_discovery_study

    a.output.parent.mkdir(parents=True, exist_ok=True)
    result = run_discovery_study(a.seeds, a.workers, a.no_fault_seeds)
    a.output.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def build_parser() -> argparse.ArgumentParser:
    from empirica.benchmark import SCENARIOS

    parser = argparse.ArgumentParser(prog="empirica", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("investigate", help="run one live investigation on a benchmark case")
    p.add_argument("--scenario", default="label_systematic", choices=[s.name for s in SCENARIOS])
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--ledger", type=Path, default=Path("artifacts/ledger.jsonl"))
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.set_defaults(run=_investigate)
    p = sub.add_parser("collect", help="collect benchmark evidence (hours on two cores)")
    p.add_argument("--seeds", type=_seeds, required=True, help="inclusive range, e.g. 500-507")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--track", default="synthetic",
                   choices=["synthetic", "independent", "housing", "adult"])
    p.add_argument("--labels", default="plenty", choices=list(CASES),
                   help="how much labelled deployment data the investigator has")
    p.add_argument("--oracle-slice", action="store_true", help="skip discovery; use true slice")
    p.add_argument("--cache", default="artifacts/data")
    p.set_defaults(run=_collect)
    p = sub.add_parser("report", help="grade a collected study")
    p.add_argument("study", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--title", default="EMPIRICA benchmark report")
    p.set_defaults(run=_report)
    for name, run, text in (("validity", _validity, "check the benchmark itself"),
                            ("discovery", _discovery, "compare slice-discovery methods")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--seeds", type=_seeds, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--workers", type=int, default=os.cpu_count())
        if name == "discovery":
            p.add_argument(
                "--no-fault-seeds",
                type=_seeds,
                default=tuple(range(1500, 1520)),
                help="inclusive seed range for the separate no-fault false-alarm track",
            )
        p.set_defaults(run=run)
    return parser


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    args = build_parser().parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
