"""Coarse performance guards. Limits are generous: they catch blow-ups, not small slowdowns."""

import time

import numpy as np

from empirica.discovery import discover, search_slices
from empirica.experiments import EXPERIMENTS
from empirica.inference import EvidenceModel
from empirica.planner import PlannerConfig, investigate
from empirica.twin import OUTCOMES


def test_discovery_handles_many_rows_and_features():
    rng = np.random.default_rng(0)
    x, e = rng.normal(size=(20_000, 20)), (rng.random(20_000) < 0.2).astype(float)
    start = time.perf_counter()
    discover(x[:10_000], e[:10_000], x[10_000:], e[10_000:])
    assert time.perf_counter() - start < 30


def test_search_cost_grows_roughly_linearly_with_rows():
    rng = np.random.default_rng(0)

    def seconds(n):
        x, e = rng.normal(size=(n, 10)), (rng.random(n) < 0.2).astype(float)
        best = np.inf
        for _ in range(3):
            start = time.perf_counter()
            search_slices(x, e)
            best = min(best, time.perf_counter() - start)
        return best

    assert seconds(16_000) < 20 * seconds(4_000)  # 4x the rows; quadratic would be 16x plus


def test_full_set_enumeration_is_affordable(toy_simulations):
    model = EvidenceModel(toy_simulations, OUTCOMES)
    menu = {n: s.cost for n, s in EXPERIMENTS.items()}
    start = time.perf_counter()
    investigate(model, {}, menu, lambda n: 0.0, PlannerConfig(budget=100))
    assert time.perf_counter() - start < 60
