"""Turn a collected study into JSON plus a Markdown report. Every number is computed here."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from empirica.benchmark.evaluate import (
    ABLATIONS,
    CaseData,
    Graded,
    Study,
    expert_rule,
    forest_on_twins,
    load_study,
    observational_guess,
    per_scenario,
    repair_table,
    score_policy,
    score_rule,
    selective_forest,
    summary,
    with_budget,
)
from empirica.hypotheses import MODELLED, Mechanism
from empirica.inference import EvidenceConfig
from empirica.ledger import code_version
from empirica.planner import PlannerConfig, Policy

BASELINES: dict[str, Callable[[CaseData], tuple[Mechanism, float, float]]] = {
    "passive evidence only (always answers)": observational_guess,
    "expert checklist (runs everything)": expert_rule,
    "random forest on twins (runs everything)": forest_on_twins,
}
BUDGETS = (4.0, 8.0, 12.0, 16.0, 20.0, 28.0)


def twin_fit(study: Study) -> dict[str, float]:
    """Standardised error of real outcomes under the twins of the *true* mechanism."""
    z = []
    for c in study.cases:
        if c.scenario.withheld or c.scenario.family != "identifiable":
            continue
        sims = c.simulated[MODELLED.index(next(iter(c.scenario.truth)))]
        value = {**c.observations, **c.outcomes}
        real = np.array([value[n] for n in c.names])
        z.append((real - sims.mean(axis=0)) / np.sqrt(sims.var(axis=0, ddof=1) + 0.02**2))
    a = np.array(z)
    return {"mean": float(a.mean()), "sd": float(a.std()),
            "within_2": float((np.abs(a) < 2).mean()), "n": int(a.size)}


def build_report(path: Path) -> dict[str, Any]:
    study = load_study(path)
    engine = score_policy(study, Policy.BUDGETED_SET)
    policies: dict[str, list[Graded]] = {"EMPIRICA (budgeted sets)": engine}
    labels = {Policy.GAIN_PER_COST: "greedy information per cost",
              Policy.GAIN: "greedy information", Policy.CHEAPEST: "cheapest first",
              Policy.EXHAUSTIVE: "run everything, same inference"}
    for policy, label in labels.items():
        policies[label] = score_policy(study, policy)
    random = [score_policy(study, Policy.RANDOM, seed=k) for k in range(5)]
    policies["random order (5 repeats)"] = [r for run in random for r in run]
    for label, rule in BASELINES.items():
        policies[label] = score_rule(study, label, rule)
    ablations = {name: summary(engine if name == "full engine" else score_policy(
        study, Policy.BUDGETED_SET, evidence, planner))
        for name, (evidence, planner) in ABLATIONS.items()}
    budget = {str(b): {label: summary(score_policy(
        study, p, EvidenceConfig(), with_budget(PlannerConfig(), b)))
        for label, p in (("budgeted sets", Policy.BUDGETED_SET),
                         ("greedy per cost", Policy.GAIN_PER_COST))} for b in BUDGETS}
    chosen: dict[str, dict[tuple[str, int], str | None]] = {
        "EMPIRICA diagnosis": {(r.scenario, r.seed): r.repair for r in engine},
        "expert checklist diagnosis": {
            (r.scenario, r.seed): r.repair
            for r in policies["expert checklist (runs everything)"]},
        "always refit on deployment slice": {
            (c.scenario.name, c.seed): "use_deployment_slice" for c in study.cases},
        "best verified repair (tries all)": {
            (c.scenario.name, c.seed): min(
                (k for k in c.repairs if k != "before"),
                key=lambda k, c=c: c.repairs[k]["verified_change"])  # type: ignore[misc]
            for c in study.cases}}
    seconds = [json.loads(line)["seconds"]
               for line in (path / "visible.jsonl").read_text().splitlines()]
    return {
        "study": study.manifest, "evaluation_code_version": code_version(),
        "n_cases": len(study.cases), "missed": [list(m) for m in study.missed],
        "policies": {k: summary(v) for k, v in policies.items()}, "ablations": ablations,
        "selective_forest": {str(t): summary(v) for t, v in selective_forest(
            study, (0.4, 0.5, 0.6, 0.7, 0.8)).items()},
        "budget": budget, "per_scenario": per_scenario(engine),
        "repairs": {k: repair_table(study, v) for k, v in chosen.items()},
        "twin_fit": twin_fit(study),
        "graded": [vars(r) for r in engine],
        "runtime": {"median_seconds_per_case": float(np.median(seconds)),
                    "total_core_hours": float(np.sum(seconds) / 3600)}}


def _pct(v: float) -> str:
    return f"{100 * v:.0f}%"


def _row(name: str, s: dict[str, Any]) -> str:
    f = s["families"]
    low, high = s["identifiable_correct_ci"]
    return (f"| {name} | {_pct(f['identifiable']['correct'])} ({_pct(low)}–{_pct(high)}) "
            f"| {_pct(f['identifiable']['wrong'])} | {_pct(f['unidentifiable']['correct'])} "
            f"| {_pct(s['false_claim_rate'])} | {s['brier']:.2f} | {s['calibration_error']:.2f} "
            f"| {s['mean_cost']:.1f} |")


HEAD = ("| Method | Cause identified (95% CI) | Wrong cause | Correctly declined "
        "| False claims | Brier | Calib. error | Cost |\n|---|---|---|---|---|---|---|---|")


def to_markdown(r: dict[str, Any], title: str) -> str:
    cfg = r["study"]["config"]
    lines = [
        f"# {title}", "",
        f"Seeds {cfg['seeds'][0]}–{cfg['seeds'][-1]}; {r['n_cases']} graded cases; "
        f"{cfg['worlds']} twins kept of {cfg['candidates']} per mechanism. "
        f"Collected with code `{r['study']['code_version'][:12]}`, "
        f"evaluated with `{r['evaluation_code_version'][:12]}`.", "",
        "Column guide. *Cause identified* and *wrong cause*: identifiable cases only. "
        "*Correctly declined*: cases where the needed experiment is unavailable. "
        "*False claims*: all graded cases in which a cause was asserted that is wrong or that the "
        "evidence could not justify. Lower is better for Brier, calibration error and cost. "
        "Intervals resample seeds.", "",
        "## Diagnosis", "", HEAD]
    lines += [_row(k, v) for k, v in r["policies"].items()]
    lines += ["", "## If the forest may decline (post hoc)", "",
              "Same random forest, still running every experiment, but answering only above a "
              "probability threshold. Added after the main results were seen.", "", HEAD]
    lines += [_row(f"forest, answers above {t}", v) for t, v in r["selective_forest"].items()]
    lines += ["", "## Ablations", "", HEAD]
    lines += [_row(k, v) for k, v in r["ablations"].items()]
    lines += ["", "## Budget", "",
              "| Budget | Budgeted sets: identified / cost | Greedy per cost: identified / cost |",
              "|---|---|---|"]
    for b, v in r["budget"].items():
        cells = [f"{_pct(s['families']['identifiable']['correct'])} / {s['mean_cost']:.1f}"
                 for s in v.values()]
        lines.append(f"| {b} | " + " | ".join(cells) + " |")
    lines += ["", "## By scenario (EMPIRICA)", "",
              "| Scenario | Family | n | Grades | Leading mechanism | Cost |",
              "|---|---|---|---|---|---|"]
    for name, s in r["per_scenario"].items():
        grades, leads = (", ".join(f"{k} {n}" for k, n in sorted(d.items(), key=lambda t: -t[1]))
                         for d in (s["grades"], s["leading"]))
        lines.append(f"| {name} | {s['family']} | {s['n']} | {grades} | {leads} "
                     f"| {s['cost']:.1f} |")
    lines += ["", "## Repairs on the sealed final test", "",
              "Mean error-rate reduction over all full-menu cases (positive is better). "
              "*Harmful*: true-slice error rose, or error elsewhere rose by over one point.", "",
              "| Repair chosen by | Verifier | Applied | Harmful | True slice | Overall "
              "| Worst group |", "|---|---|---|---|---|---|---|"]
    for name, t in r["repairs"].items():
        for gate, v in t.items():
            lines.append(f"| {name} | {'on' if gate == 'verified' else 'off'} "
                         f"| {v['applied']}/{v['n']} | {v['harmful']} "
                         f"| {100 * v['mean_slice_gain']:+.1f} pts "
                         f"| {100 * v['mean_overall_gain']:+.1f} pts "
                         f"| {100 * v['mean_worst_group_gain']:+.1f} pts |")
    fit, run = r["twin_fit"], r["runtime"]
    lines += ["", "## Checks", "",
              f"- Twin realism: standardised residuals of real outcomes under the true "
              f"mechanism's twins have mean {fit['mean']:.2f} and SD {fit['sd']:.2f} "
              f"(ideal 0 and 1); {_pct(fit['within_2'])} fall within ±2.",
              f"- Cases with no confirmed slice: {len(r['missed'])}.",
              f"- Runtime: median {run['median_seconds_per_case']:.0f} s per case on one core, "
              f"{run['total_core_hours']:.1f} core-hours in total.", ""]
    return "\n".join(lines)


def write_report(path: Path, output: Path, title: str) -> dict[str, Any]:
    report = build_report(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(report, indent=1))
    output.with_suffix(".md").write_text(to_markdown(report, title), encoding="utf-8")
    return report
