"""Benchmark execution: compute expensive evidence once, then replay any planning policy on it.

Stage 1 (:func:`collect_case`) builds a case, runs discovery, simulates the twins, executes every
experiment on the real site and evaluates every repair. Stage 2 (in ``evaluate``) replays policies
over those cached outcomes. All policies therefore see identical evidence, so differences between
them are differences in planning. The evaluator-only fields are written to a separate file.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from empirica.benchmark.generator import (
    SCENARIOS,
    CaseConfig,
    Environment,
    Scenario,
    SealedTruth,
    make_case,
)
from empirica.benchmark.realdata import RealWorld
from empirica.discovery import DiscoveryConfig, discover
from empirica.experiments import EXPERIMENTS, Workbench, to_scale
from empirica.learner import LearnerConfig, errors, fit
from empirica.ledger import code_version, data_version, digest
from empirica.repair import (
    REPAIRS,
    Predictor,
    RepairContext,
    audit_groups,
    baseline,
    verify_repair,
)
from empirica.twin import OUTCOMES, simulate_outcomes
from empirica.types import FloatArray, IntArray, Slice

BASE_SCENARIOS = tuple(s for s in SCENARIOS if not s.withheld)


@dataclass(frozen=True)
class StudyConfig:
    seeds: tuple[int, ...]
    worlds: int = 16
    candidates: int = 64
    oracle_slice: bool = False
    real_data: str | None = None  # path to housing.csv selects the semi-synthetic track
    case: CaseConfig = field(default_factory=CaseConfig)
    learner: LearnerConfig = field(default_factory=LearnerConfig)
    discovery: DiscoveryConfig = field(default_factory=DiscoveryConfig)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))  # type: ignore[no-any-return]


def _final_metrics(p: Predictor, truth_mask: np.ndarray, x: FloatArray, y: IntArray,
                   where: Slice) -> dict[str, float]:
    wrong = ((p.proba(x) > 0.5).astype(int) != y).astype(float)
    groups = [float(wrong[m].mean()) for m in audit_groups(x, where).values()]
    return {"slice": float(wrong[truth_mask].mean()), "overall": float(wrong.mean()),
            "outside": float(wrong[~truth_mask].mean()),
            "worst_group": max([*groups, float(wrong[where.mask(x)].mean())])}


def evaluate_repairs(env: Environment, truth: SealedTruth, where: Slice, learner: LearnerConfig,
                     suspect: int) -> dict[str, Any]:
    """Investigator-side verification plus evaluator-side final metrics for every repair."""
    ctx = RepairContext(env, where, learner, suspect)
    before = baseline(ctx)
    inside = truth.where.mask(truth.x_final)
    out: dict[str, Any] = {
        "before": _final_metrics(before, inside, truth.x_final, truth.y_final, truth.where)}
    for name, build in REPAIRS.items():
        after = build(ctx)
        report = verify_repair(name, before, after, *env.verification, where)
        out[name] = {
            "decision": str(report.decision), "reasons": list(report.reasons),
            "verified_change": report.target.change,
            "final": _final_metrics(after, inside, truth.x_final, truth.y_final, truth.where)}
    return out


def collect_case(scenario: Scenario, seed: int, config: StudyConfig) -> dict[str, Any]:
    """Everything about one case, split into ``visible`` and ``sealed`` parts."""
    start = time.perf_counter()
    with threadpool_limits(1):
        world = RealWorld(scenario, seed, Path(config.real_data)) if config.real_data else None
        env, truth = make_case(scenario, seed, config.case, world)
        data = env.data
        model = fit(config.learner, data.x_train, data.y_train)
        findings = discover(env.search[0], errors(model, *env.search), data.x_deploy,
                            errors(model, data.x_deploy, data.y_deploy), config.discovery)
        confirmed = [f for f in findings if f.confirmed]
        true_mask = truth.where.mask(truth.x_final)
        overlaps = [float((f.where.mask(truth.x_final) & true_mask).sum()
                          / (f.where.mask(truth.x_final) | true_mask).sum()) for f in findings]
        visible: dict[str, Any] = {
            "case_id": digest({"s": scenario.name, "seed": seed})[:12],
            "dataset_version": data_version(data), "seed": seed,
            "findings": [{"slice": f.where.describe(), "search_lift": f.search_lift,
                          "confirm_lift": f.confirm_lift, "p_adjusted": f.p_adjusted,
                          "confirmed": f.confirmed} for f in findings]}
        sealed: dict[str, Any] = {"case_id": visible["case_id"], "scenario": scenario.name,
                                  "true_slice": truth.where.describe(), "overlaps": overlaps}
        where = truth.where if config.oracle_slice else (
            confirmed[0].where if confirmed else None)
        visible["slice"] = where.describe() if where else None
        if where is not None:
            bench = Workbench(env, where, config.learner, seed)
            visible["observations"] = bench.observe()
            raw = {n: EXPERIMENTS[n].run(bench).value for n in EXPERIMENTS}
            visible["outcomes"] = {n: to_scale(n, v) for n, v in raw.items()}
            visible["simulated"] = simulate_outcomes(
                env, where, config.learner, worlds=config.worlds,
                candidates=config.candidates, seed=seed).tolist()
            sealed["repairs"] = evaluate_repairs(env, truth, where, config.learner,
                                                 bench.suspect_feature)
    visible["seconds"] = time.perf_counter() - start
    return {"visible": visible, "sealed": sealed}


def _job(args: tuple[Scenario, int, StudyConfig]) -> dict[str, Any]:
    return collect_case(*args)


def run_study(config: StudyConfig, output: Path, workers: int | None = None,
              scenarios: tuple[Scenario, ...] = BASE_SCENARIOS) -> None:
    """Collect all cases. Appends as cases finish and resumes an interrupted run."""
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"config": config.to_dict(), "code_version": code_version(),
                "outcomes": list(OUTCOMES), "scenarios": [s.name for s in scenarios]}
    path = output / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        if {k: old[k] for k in ("config", "outcomes")} != {
                k: manifest[k] for k in ("config", "outcomes")}:
            raise ValueError(f"{output} holds a different study; choose another directory")
    else:
        path.write_text(json.dumps(manifest, indent=2))
    done = set()
    sealed_path = output / "sealed.jsonl"
    if sealed_path.exists():
        done = {json.loads(line)["case_id"] for line in sealed_path.read_text().splitlines()}
    jobs = [(s, seed, config) for seed in config.seeds for s in scenarios
            if digest({"s": s.name, "seed": seed})[:12] not in done]
    with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
        for k, result in enumerate(pool.map(_job, jobs), 1):
            with (output / "visible.jsonl").open("a") as f:
                f.write(json.dumps(result["visible"]) + "\n")
            with sealed_path.open("a") as f:
                f.write(json.dumps(result["sealed"]) + "\n")
            print(f"[{k}/{len(jobs)}] {result['sealed']['scenario']} "
                  f"seed={result['visible']['seed']} {result['visible']['seconds']:.0f}s",
                  flush=True)
