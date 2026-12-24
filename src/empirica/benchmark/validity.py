"""Evidence that the benchmark itself is sound, independent of the engine.

Two questions, answered with real experiment outcomes on the true slice and no twins:

1. Do faults respond to interventions as documented? (response table)
2. Are designed-equivalent faults truly inseparable without the decisive measurement, and
   separable with it? A classifier trained on *benchmark labels* across seeds, which the engine
   never gets, estimates how separable they are.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from threadpoolctl import threadpool_limits

from empirica.benchmark.generator import SCENARIOS, Fault, Scenario, make_case
from empirica.experiments import Workbench
from empirica.learner import LearnerConfig
from empirica.twin import OUTCOMES, outcome_vector

PAIRS = ((Fault.LABEL_SYSTEMATIC, Fault.CONCEPT_REVERSE, "audit_labels"),
         (Fault.MISSING, Fault.CONCEPT_DECOUPLE, "remeasure"))


def _real_outcomes(args: tuple[Scenario, int]) -> tuple[str, int, list[float]]:
    scenario, seed = args
    with threadpool_limits(1):
        env, truth = make_case(scenario, seed)
        bench = Workbench(env, truth.where, LearnerConfig(), seed)
        return scenario.name, seed, outcome_vector(bench).tolist()


def _accuracy(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    model = RandomForestClassifier(300, min_samples_leaf=2, random_state=0)
    predicted = cross_val_predict(model, x, y, groups=groups, cv=GroupKFold(10))
    return float((predicted == y).mean())


def run_validity(seeds: tuple[int, ...], workers: int = 2) -> dict[str, Any]:
    scenarios = [s for s in SCENARIOS if not s.withheld]
    # The two members of a pair use different seeds, so they are not matched replicas.
    offset = {str(b): 100_000 for _, b, _ in PAIRS}
    jobs = [(s, k + offset.get(s.name, 0)) for s in scenarios for k in seeds]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(_real_outcomes, jobs, chunksize=4))
    names = np.array([r[0] for r in rows])
    x = np.array([r[2] for r in rows])
    seed = np.array([r[1] for r in rows]) % 100_000
    table = {s.name: {"mean": dict(zip(OUTCOMES, x[names == s.name].mean(axis=0).tolist(),
                                       strict=True)),
                      "sd": dict(zip(OUTCOMES, x[names == s.name].std(axis=0, ddof=1).tolist(),
                                     strict=True))}
             for s in scenarios}
    pairs = []
    for a, b, decisive in PAIRS:
        pick = np.isin(names, [str(a), str(b)])
        keep = np.array([n != decisive for n in OUTCOMES])
        pairs.append({"pair": [str(a), str(b)], "decisive": decisive,
                      "accuracy_with": _accuracy(x[pick], names[pick], seed[pick]),
                      "accuracy_without": _accuracy(x[pick][:, keep], names[pick], seed[pick]),
                      "n": int(pick.sum())})
    single = np.isin(names, [s.name for s in scenarios if s.family == "identifiable"])
    truth = np.array([str(next(iter(s.truth))) for s in scenarios])
    mechanism = np.array([truth[[s.name for s in scenarios].index(n)] for n in names])
    return {"seeds": list(seeds), "response": table, "pairs": pairs,
            "supervised_ceiling": _accuracy(x[single], mechanism[single], seed[single])}
