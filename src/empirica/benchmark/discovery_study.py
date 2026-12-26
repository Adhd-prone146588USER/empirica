"""Compare slice-discovery methods given the same labelled deployment rows.

Baselines are reimplementations: the v0.1 scanner, a depth-2 error tree, and the SliceLine
scoring function over this package's candidate grid. They are not the original systems.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from empirica.benchmark.generator import SCENARIOS, Scenario, make_case
from empirica.discovery import discover
from empirica.excess_discovery import ExcessConfig, discover_excess, out_of_fold_reference_errors
from empirica.learner import LearnerConfig, errors, fit
from empirica.legacy_discovery import discover_error_slices
from empirica.types import Condition, FloatArray, Slice

Found = tuple[Slice, float] | None
METHODS = (
    "v0.2 split search", "reference-conditioned", "v0.1 scanner",
    "error tree", "SliceLine score",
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


def _case(args: tuple[Scenario, int]) -> list[dict[str, Any]]:
    scenario, seed = args
    with threadpool_limits(1):
        env, truth = make_case(scenario, seed)
        d = env.data
        model = fit(LearnerConfig(), d.x_train, d.y_train)
        e1, e2 = errors(model, *env.search), errors(model, d.x_deploy, d.y_deploy)
        x, e = np.vstack([env.search[0], d.x_deploy]), np.concatenate([e1, e2])
        first = next((f for f in discover(env.search[0], e1, d.x_deploy, e2) if f.confirmed), None)
        reference_errors = out_of_fold_reference_errors(
            LearnerConfig(), d.x_train, d.y_train, n_splits=5, random_state=seed
        )
        excess = next((f for f in discover_excess(
            d.x_train, reference_errors, env.search[0], e1, d.x_deploy, e2,
            ExcessConfig(random_state=seed),
        ) if f.confirmed), None)
        found = dict(zip(METHODS, (
            (first.where, first.confirm_lift) if first else None,
            (excess.where, excess.confirm_excess) if excess else None,
            v01_scanner(x, e), error_tree(x, e), sliceline_score(x, e)), strict=True))
        final_err = errors(model, truth.x_final, truth.y_final)
        true = truth.where.mask(truth.x_final)
        rows = []
        for method, hit in found.items():
            row: dict[str, Any] = {"scenario": scenario.name, "seed": seed, "method": method,
                                   "found": hit is not None}
            if hit is not None:
                m = hit[0].mask(truth.x_final)
                row |= {"iou": float((m & true).sum() / (m | true).sum()),
                        "precision": float(true[m].mean()), "recall": float(m[true].mean()),
                        "inflation": hit[1] - float(final_err[m].mean() - final_err[~m].mean())}
            rows.append(row)
        return rows


def run_discovery_study(seeds: tuple[int, ...], workers: int = 2) -> dict[str, Any]:
    # Deployment-label faults are excluded: final labels are clean, so lifts are not comparable.
    faulty = [s for s in SCENARIOS
              if not s.withheld and s.name not in ("none", "deploy_label_error")]
    jobs = [(s, k) for s in faulty for k in seeds]
    with ProcessPoolExecutor(workers) as pool:
        frame = pd.DataFrame([r for rows in pool.map(_case, jobs, chunksize=2) for r in rows])
    out = {}
    for method in METHODS:
        g = frame[frame.method == method]
        out[method] = {"n": len(g), "found": float(g.found.mean()),
                       "recovered_iou_over_half": float((g.iou.fillna(0) > 0.5).mean()),
                       "mean_iou": float(g.iou.fillna(0).mean()),
                       "precision": float(g.precision.mean()), "recall": float(g.recall.mean()),
                       "lift_inflation": float(g.inflation.mean())}
    return {"seeds": list(seeds), "methods": out, "null": _null_alarms()}


def _null_alarms(runs: int = 60) -> dict[str, float]:
    """Share of datasets with *homogeneous* error in which each method reports a slice."""
    rng = np.random.default_rng(0)
    alarms = dict.fromkeys(METHODS, 0)
    for _ in range(runs):
        x, e = rng.normal(size=(2000, 6)), (rng.random(2000) < 0.25).astype(float)
        alarms[METHODS[0]] += any(f.confirmed for f in
                                  discover(x[:1000], e[:1000], x[1000:], e[1000:]))
        excess = discover_excess(
            x[:1000], e[:1000], x[1000:1500], e[1000:1500], x[1500:], e[1500:]
        )
        alarms[METHODS[1]] += any(f.confirmed for f in excess)
        alarms[METHODS[2]] += v01_scanner(x, e) is not None
        alarms[METHODS[3]] += error_tree(x, e) is not None
        alarms[METHODS[4]] += sliceline_score(x, e) is not None
    return {m: k / runs for m, k in alarms.items()}
