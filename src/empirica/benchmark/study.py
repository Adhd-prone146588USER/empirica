"""Benchmark execution: compute expensive evidence once, then replay any planning policy on it.

Stage 1 (:func:`collect_case`) builds a case, runs discovery, simulates the twins, executes every
experiment on the real site and evaluates every repair. Stage 2 (in ``evaluate``) replays policies
over those cached outcomes. All policies therefore see identical evidence, so differences between
them are differences in planning. The evaluator-only fields are written to a separate file.
"""

from __future__ import annotations

import json
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from empirica.benchmark.evaluate import ALL_SCENARIOS, compounds_needed
from empirica.benchmark.generator import (
    SCENARIOS,
    CaseConfig,
    Environment,
    Population,
    Scenario,
    SealedTruth,
    make_case,
)
from empirica.benchmark.realdata import RealWorld
from empirica.discovery import DiscoveryConfig, discover
from empirica.experiments import EXPERIMENTS, Workbench, to_scale
from empirica.hypotheses import Compound
from empirica.learner import LearnerConfig, errors, fit
from empirica.ledger import code_version, data_version, digest
from empirica.repair import (
    REPAIRS,
    Predictor,
    RepairContext,
    audit_groups,
    baseline,
    estimate_repairs,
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
    track: str = "synthetic"  # or "independent", or the name of a real dataset
    data_path: str | None = None  # local CSV, for real datasets only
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
    """Investigator-side estimates and verification plus evaluator-side final metrics."""
    ctx = RepairContext(env.data, where, learner, suspect,
                        env.acquire_training(where, Workbench.ACQUIRE_ROWS))
    estimates = {e.repair: e for e in estimate_repairs(ctx)}
    before = baseline(ctx)
    inside = truth.where.mask(truth.x_final)
    out: dict[str, Any] = {
        "before": _final_metrics(before, inside, truth.x_final, truth.y_final, truth.where)}
    for name, spec in REPAIRS.items():
        after = spec.build(ctx)
        report = verify_repair(name, before, after, *env.verification, where)
        out[name] = {
            "decision": str(report.decision), "reasons": list(report.reasons),
            "verified_change": report.target.change, "estimate": estimates[name].score,
            "final": _final_metrics(after, inside, truth.x_final, truth.y_final, truth.where)}
    return out


def make_world(scenario: Scenario, seed: int, config: StudyConfig) -> Population | None:
    """Population for a track, or ``None`` for the default synthetic one."""
    if config.track == "synthetic":
        return None
    if config.track == "independent":
        from empirica.benchmark.independent import IndependentWorld

        return IndependentWorld(scenario, seed)
    if config.data_path is None:
        raise ValueError(f"track {config.track!r} needs data_path")
    return RealWorld(scenario, seed, Path(config.data_path), config.track)


def second_stage_pairs(visible: dict[str, Any], base: Scenario) -> tuple[Compound, ...]:
    """Compounds the default engine would simulate for this case or its withheld variants."""
    pairs: set[Compound] = set()
    for scenario in (s for s in ALL_SCENARIOS if s.faults == base.faults):
        pairs |= set(compounds_needed(np.array(visible["simulated"]), visible["observations"],
                                      visible["outcomes"], scenario.withheld))
    return tuple(sorted(pairs))


def collect_case(scenario: Scenario, seed: int, config: StudyConfig) -> dict[str, Any]:
    """Everything about one case, split into ``visible`` and ``sealed`` parts."""
    from empirica.benchmark.independent import EmptyRegionError

    try:
        return _collect_case(scenario, seed, config)
    except EmptyRegionError as exc:
        # The slice holds only values written by the fault, so new rows cannot be collected in it.
        # Counted with the cases in which no slice was found.
        case_id = digest({"s": scenario.name, "seed": seed})[:12]
        return {"visible": {"case_id": case_id, "seed": seed, "findings": [], "slice": None,
                            "uncollected": str(exc), "seconds": 0.0, "peak_rss_mb": 0.0},
                "sealed": {"case_id": case_id, "scenario": scenario.name, "overlaps": []}}


def _collect_case(scenario: Scenario, seed: int, config: StudyConfig) -> dict[str, Any]:
    start = time.perf_counter()
    with threadpool_limits(1):
        world = make_world(scenario, seed, config)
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
            pairs = second_stage_pairs(visible, scenario)
            if pairs:
                extra = simulate_outcomes(
                    env, where, config.learner, worlds=config.worlds,
                    candidates=config.candidates, seed=seed, mechanisms=pairs)
                visible["compounds"] = {str(p): e.tolist()
                                        for p, e in zip(pairs, extra, strict=True)}
            sealed["repairs"] = evaluate_repairs(env, truth, where, config.learner,
                                                 bench.suspect_feature)
    visible["seconds"] = time.perf_counter() - start
    visible["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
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
