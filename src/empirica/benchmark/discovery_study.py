"""Compare slice-discovery methods with isolated search, confirmation and final-test cohorts.

Baselines are reimplementations: the v0.1 scanner, a depth-2 error tree, and the SliceLine
scoring function over this package's candidate grid. They are not the original systems.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from empirica.benchmark.generator import SCENARIOS, Scenario, make_case
from empirica.discovery import discover
from empirica.excess_discovery import ExcessConfig, discover_excess
from empirica.learner import LearnerConfig, errors, fit
from empirica.ledger import code_version
from empirica.legacy_discovery import discover_error_slices
from empirica.reference_estimators import (
    CoarsenedConfig,
    MatchedConfig,
    discover_coarsened_reference,
    discover_matched_reference,
)
from empirica.types import Condition, FloatArray, IntArray, Slice

Found = tuple[Slice, float] | None
METHODS = (
    "v0.2 split search", "matched reference (A)", "reference-conditioned (B)",
    "coarsened reference (C)", "v0.1 scanner", "error tree", "SliceLine score",
)


def v01_scanner(x: FloatArray, err: FloatArray) -> Found:
    frame = pd.DataFrame(x, columns=[f"x{j}" for j in range(x.shape[1])])
    frame["target"] = 0
    # v0.1 silently ignored every feature after the sixth; scan them all for a fair comparison.
    r = discover_error_slices(frame, err.astype(int), max_features=x.shape[1])
    if r.empty or r.q_value.iloc[0] > 0.05:
        return None
    top = r.iloc[0]
    return (Slice(tuple(Condition(int(c["feature"][1:]), c["operator"], c["threshold"])
                        for c in top["conditions"])), float(top.error_rate_lift))


def error_tree(x: FloatArray, err: FloatArray) -> Found:
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=0.05, random_state=0).fit(x, err)
    t = tree.tree_
    best: Found = None

    def walk(node: int, conditions: tuple[Condition, ...]) -> None:
        nonlocal best
        if t.children_left[node] == -1:
            if conditions:
                where = Slice(conditions)
                m = where.mask(x)
                lift = float(err[m].mean() - err[~m].mean())
                if best is None or lift > best[1]:
                    best = (where, lift)
            return
        f, cut = int(t.feature[node]), float(t.threshold[node])
        walk(t.children_left[node], (*conditions, Condition(f, "<=", cut)))
        walk(t.children_right[node], (*conditions, Condition(f, ">", cut)))

    walk(0, ())
    return best


def sliceline_score(x: FloatArray, err: FloatArray, alpha: float = 0.95) -> Found:
    conditions = [Condition(j, op, float(q)) for j in range(x.shape[1])
                  for q in np.unique(np.quantile(x[:, j], np.linspace(0.1, 0.9, 17)))
                  for op in (">", "<=")]
    m = np.column_stack([c.mask(x) for c in conditions]).astype(float)
    n = m.T @ m
    e = m.T @ (m * err[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        score = alpha * (e / n / err.mean() - 1) - (1 - alpha) * (len(x) / n - 1)
    score[n < max(32, 0.01 * len(x))] = -np.inf
    i, k = np.unravel_index(np.argmax(score), score.shape)
    where = Slice((conditions[i],) if i == k else (conditions[i], conditions[k]))
    inside = where.mask(x)
    if inside.all():
        return None
    return where, float(err[inside].mean() - err[~inside].mean())


def _confirm_candidate(
    candidate: Found, x_confirm: FloatArray, err_confirm: FloatArray, alpha: float = 0.05
) -> Found:
    """Confirm one search-selected candidate on untouched rows against its complement."""
    if candidate is None:
        return None
    where, _ = candidate
    mask = where.mask(x_confirm)
    n_inside, n_outside = int(mask.sum()), int((~mask).sum())
    if n_inside == 0 or n_outside == 0:
        return None
    a = int(err_confirm[mask].sum())
    b = int(err_confirm[~mask].sum())
    p_value = float(fisher_exact(
        [[a, n_inside - a], [b, n_outside - b]], alternative="greater"
    ).pvalue)
    lift = float(err_confirm[mask].mean() - err_confirm[~mask].mean())
    return (where, lift) if lift > 0 and p_value <= alpha else None


def _heuristic_baselines(
    x_search: FloatArray,
    err_search: FloatArray,
    x_confirm: FloatArray,
    err_confirm: FloatArray,
) -> dict[str, Found]:
    """Select heuristic candidates on search rows only; confirm each once on held-out rows."""
    candidates = {
        METHODS[4]: v01_scanner(x_search, err_search),
        METHODS[5]: error_tree(x_search, err_search),
        METHODS[6]: sliceline_score(x_search, err_search),
    }
    return {
        name: _confirm_candidate(candidate, x_confirm, err_confirm)
        for name, candidate in candidates.items()
    }


def _fit_reference_cohort(
    x_train: FloatArray, y_train: IntArray, seed: int
) -> tuple[Any, FloatArray, IntArray, FloatArray]:
    """Fit one frozen predictor and score a disjoint historical holdout with that predictor."""
    x_fit, x_reference, y_fit, y_reference = train_test_split(
        x_train, y_train, test_size=0.25, random_state=seed, stratify=y_train
    )
    model = fit(LearnerConfig(), x_fit, y_fit)
    reference_errors = errors(model, x_reference, y_reference)
    return model, x_reference, y_reference, reference_errors


def _case(args: tuple[Scenario, int]) -> list[dict[str, Any]]:
    scenario, seed = args
    with threadpool_limits(1):
        env, truth = make_case(scenario, seed)
        d = env.data
        # Freeze one predictor on the fit cohort. Score a disjoint historical reference cohort
        # and both deployment partitions with that exact same predictor.
        model, x_reference, _y_reference, reference_errors = _fit_reference_cohort(
            d.x_train, d.y_train, seed
        )
        e1 = errors(model, *env.search)
        e2 = errors(model, d.x_deploy, d.y_deploy)
        first = next((f for f in discover(env.search[0], e1, d.x_deploy, e2) if f.confirmed), None)
        matched = next((f for f in discover_matched_reference(
            x_reference, reference_errors, env.search[0], e1, d.x_deploy, e2,
            MatchedConfig(random_state=seed),
        ) if f.confirmed), None)
        excess = next((f for f in discover_excess(
            x_reference, reference_errors, env.search[0], e1, d.x_deploy, e2,
            ExcessConfig(random_state=seed),
        ) if f.confirmed), None)
        coarsened = next((f for f in discover_coarsened_reference(
            x_reference, reference_errors, env.search[0], e1, d.x_deploy, e2,
            CoarsenedConfig(random_state=seed),
        ) if f.confirmed), None)
        heuristic = _heuristic_baselines(env.search[0], e1, d.x_deploy, e2)
        found = {
            METHODS[0]: (first.where, first.confirm_lift) if first else None,
            METHODS[1]: (matched.where, matched.confirm_excess) if matched else None,
            METHODS[2]: (excess.where, excess.confirm_excess) if excess else None,
            METHODS[3]: (coarsened.where, coarsened.confirm_excess) if coarsened else None,
            METHODS[4]: heuristic[METHODS[4]],
            METHODS[5]: heuristic[METHODS[5]],
            METHODS[6]: heuristic[METHODS[6]],
        }
        final_err = errors(model, truth.x_final, truth.y_final)
        true = truth.where.mask(truth.x_final)
        rows = []
        for method, hit in found.items():
            row: dict[str, Any] = {"scenario": scenario.name, "seed": seed, "method": method,
                                   "found": hit is not None}
            if hit is not None:
                m = hit[0].mask(truth.x_final)
                row |= {"iou": float((m & true).sum() / (m | true).sum()),
                        "precision": float(true[m].mean()), "recall": float(m[true].mean())}
                # Reference-conditioned excess and slice-vs-complement lift are different
                # estimands; do not subtract one from the other.
                if method not in (METHODS[1], METHODS[2], METHODS[3]):
                    row["lift_gap"] = hit[1] - float(
                        final_err[m].mean() - final_err[~m].mean()
                    )
            rows.append(row)
        return rows


def run_discovery_study(
    seeds: tuple[int, ...],
    workers: int = 2,
    no_fault_seeds: tuple[int, ...] = tuple(range(1500, 1520)),
) -> dict[str, Any]:
    """Compare methods on fault cases and a separately seeded no-fault generator track.

    No-fault cases contribute only detection/false-alarm rates. Their generated slice is not
    a planted failure, so overlap, precision and recall are deliberately not scored.
    """
    faulty = [
        scenario for scenario in SCENARIOS
        if not scenario.withheld and scenario.name not in ("none", "deploy_label_error")
    ]
    jobs = [(scenario, seed) for scenario in faulty for seed in seeds]
    no_fault_scenario = next(scenario for scenario in SCENARIOS if scenario.name == "none")
    no_fault_jobs = [(no_fault_scenario, seed) for seed in no_fault_seeds]
    with ProcessPoolExecutor(workers) as pool:
        frame = pd.DataFrame([
            row for rows in pool.map(_case, jobs, chunksize=2) for row in rows
        ])
        no_fault_frame = pd.DataFrame([
            row for rows in pool.map(_case, no_fault_jobs, chunksize=2) for row in rows
        ]) if no_fault_jobs else pd.DataFrame(columns=["method", "found"])

    out: dict[str, Any] = {}
    for method in METHODS:
        group = frame[frame.method == method]
        iou = group["iou"] if "iou" in group else pd.Series(np.zeros(len(group)))
        precision = group["precision"] if "precision" in group else pd.Series(dtype=float)
        recall = group["recall"] if "recall" in group else pd.Series(dtype=float)
        lift_gap = group["lift_gap"] if "lift_gap" in group else pd.Series(dtype=float)
        out[method] = {
            "n": len(group),
            "found": float(group.found.mean()),
            "recovered_iou_over_half": float((iou.fillna(0) > 0.5).mean()),
            "mean_iou": float(iou.fillna(0).mean()),
            "precision_when_found": (
                float(precision.mean()) if precision.notna().any() else None
            ),
            "recall_when_found": float(recall.mean()) if recall.notna().any() else None,
            "confirm_lift_gap_when_comparable": (
                float(lift_gap.mean()) if lift_gap.notna().any() else None
            ),
        }
    return {
        "protocol": "benchmarks/DISCOVERY_PROTOCOL.md",
        "code_version": code_version(),
        "seeds": list(seeds),
        "methods": out,
        "no_fault_seeds": list(no_fault_seeds),
        "no_fault_generated": _no_fault_alarm_summary(no_fault_frame),
        "no_fault_cases": json.loads(
            no_fault_frame[["scenario", "seed", "method", "found"]].to_json(
                orient="records"
            )
        ),
        "null_runs": 60,
        "null": _null_alarms(),
        "historically_hard_null_runs": 60,
        "historically_hard_null": _historically_hard_null_alarms(),
        "covariate_shift_null_runs": 60,
        "covariate_shift_null": _covariate_shift_null_alarms(),
        "cases": json.loads(frame.to_json(orient="records")),
    }


def _no_fault_alarm_summary(frame: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Summarise generated no-fault cases without treating their arbitrary slice as truth."""
    result: dict[str, dict[str, float | int]] = {}
    for method in METHODS:
        group = frame[frame.method == method]
        n = len(group)
        alarms = int(group.found.sum()) if n else 0
        result[method] = {
            "runs": n,
            "false_alarms": alarms,
            "false_alarm_rate": alarms / n if n else 0.0,
        }
    return result


def _dataset_alarms(
    x_reference: FloatArray,
    error_reference: FloatArray,
    x_search: FloatArray,
    error_search: FloatArray,
    x_confirm: FloatArray,
    error_confirm: FloatArray,
) -> dict[str, bool]:
    """Run every discovery method once on a reference/search/confirmation dataset."""
    alarms = {
        METHODS[0]: any(
            finding.confirmed for finding in discover(
                x_search, error_search, x_confirm, error_confirm
            )
        ),
        METHODS[1]: any(
            finding.confirmed for finding in discover_matched_reference(
                x_reference, error_reference, x_search, error_search, x_confirm, error_confirm
            )
        ),
        METHODS[2]: any(
            finding.confirmed for finding in discover_excess(
                x_reference, error_reference, x_search, error_search, x_confirm, error_confirm
            )
        ),
        METHODS[3]: any(
            finding.confirmed for finding in discover_coarsened_reference(
                x_reference, error_reference, x_search, error_search, x_confirm, error_confirm
            )
        ),
    }
    heuristic = _heuristic_baselines(x_search, error_search, x_confirm, error_confirm)
    alarms.update({name: finding is not None for name, finding in heuristic.items()})
    return alarms


def _alarm_rates(
    runs: int,
    seed: int,
    cohort_factory: Any,
) -> dict[str, float]:
    """Evaluate a deterministic collection of no-new-failure control datasets."""
    if runs < 1:
        raise ValueError("control run count must be positive")
    rng = np.random.default_rng(seed)
    counts = dict.fromkeys(METHODS, 0)
    for _ in range(runs):
        x_reference, error_reference = cohort_factory(rng, 800, "reference")
        x_search, error_search = cohort_factory(rng, 600, "search")
        x_confirm, error_confirm = cohort_factory(rng, 600, "confirm")
        alarms = _dataset_alarms(
            x_reference, error_reference, x_search, error_search, x_confirm, error_confirm
        )
        for method, alarmed in alarms.items():
            counts[method] += int(alarmed)
    return {method: float(counts[method] / runs) for method in METHODS}


def _hard_subgroup_cohort(
    rng: np.random.Generator, n: int, _partition: str
) -> tuple[FloatArray, FloatArray]:
    """Same population with a historically difficult subgroup and no deployment fault."""
    x = rng.normal(size=(n, 6))
    probability = np.where(x[:, 0] > 1.0, 0.56, 0.08)
    error = (rng.random(n) < probability).astype(float)
    return x, error


def _shifted_risk_cohort(
    rng: np.random.Generator, n: int, partition: str
) -> tuple[FloatArray, FloatArray]:
    """Covariate shift with an unchanged conditional error function."""
    shift = 0.0 if partition == "reference" else 0.6
    x = rng.normal(size=(n, 6))
    x[:, 0] += shift
    probability = np.where(x[:, 0] > 1.0, 0.56, 0.08)
    error = (rng.random(n) < probability).astype(float)
    return x, error


def _null_alarms(runs: int = 60) -> dict[str, float]:
    """False alarms under homogeneous error, with no subgroup-specific risk."""
    rng = np.random.default_rng(0)
    counts = dict.fromkeys(METHODS, 0)
    for _ in range(runs):
        x, error = rng.normal(size=(2000, 6)), (
            rng.random(2000) < 0.25
        ).astype(float)
        alarms = _dataset_alarms(
            x[:800], error[:800], x[800:1400], error[800:1400],
            x[1400:], error[1400:],
        )
        for method, alarmed in alarms.items():
            counts[method] += int(alarmed)
    return {method: float(counts[method] / runs) for method in METHODS}


def _historically_hard_null_alarms(runs: int = 60) -> dict[str, float]:
    """False alarms when a subgroup is historically hard but unchanged at deployment."""
    return _alarm_rates(runs, 8100, _hard_subgroup_cohort)


def _covariate_shift_null_alarms(runs: int = 60) -> dict[str, float]:
    """False alarms under covariate shift with no change in P(error | X)."""
    return _alarm_rates(runs, 8200, _shifted_risk_cohort)
