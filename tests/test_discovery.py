"""Discovery: statistical correctness, negative controls and genuine recovery."""

import numpy as np
import pytest
from scipy.stats import binom

from empirica.benchmark import CaseConfig
from empirica.discovery import discover, holm, search_slices
from empirica.learner import LearnerConfig, errors, fit
from empirica.types import Condition, Slice


def _planted(rng, n, base=0.2, extra=0.25):
    x = rng.normal(size=(n, 6))
    region = (x[:, 1] > 0.4) & (x[:, 4] <= 0.0)
    return x, (rng.random(n) < base + extra * region).astype(float), region


def test_family_wise_error_is_controlled_when_error_is_homogeneous():
    runs, alarms = 200, 0
    rng = np.random.default_rng(0)
    for _ in range(runs):
        x1, x2 = rng.normal(size=(600, 5)), rng.normal(size=(600, 5))
        e1, e2 = (rng.random(600) < 0.25).astype(float), (rng.random(600) < 0.25).astype(float)
        alarms += any(f.confirmed for f in discover(x1, e1, x2, e2))
    # Reject only if the count would be a 1-in-1000 event at the nominal 5% level.
    assert alarms <= binom.ppf(0.999, runs, 0.05)


def test_confirmation_removes_the_winners_curse():
    rng = np.random.default_rng(1)
    search, confirm = [], []
    for _ in range(40):
        x1, x2 = rng.normal(size=(600, 5)), rng.normal(size=(600, 5))
        e1, e2 = (rng.random(600) < 0.25).astype(float), (rng.random(600) < 0.25).astype(float)
        found = discover(x1, e1, x2, e2)
        search += [f.search_lift for f in found]
        confirm += [f.confirm_lift for f in found]
    assert np.mean(search) > 0.08  # true lift is zero: search estimates are badly inflated
    assert abs(np.mean(confirm)) < 0.02


def test_planted_region_is_recovered_and_disappears_when_the_plant_is_removed():
    rng = np.random.default_rng(2)
    for extra, expected in ((0.25, True), (0.0, False)):
        x1, e1, _ = _planted(rng, 2000, extra=extra)
        x2, e2, region = _planted(rng, 2000, extra=extra)
        good = [f for f in discover(x1, e1, x2, e2) if f.confirmed
                and (f.where.mask(x2) & region).sum() / (f.where.mask(x2) | region).sum() > 0.6]
        assert bool(good) is expected


def test_injected_fault_changes_what_is_found(small_case):
    """The counterfactual v0.1 lacked: with the fault removed, the region is not 'found'."""
    overlap = {"label_systematic": [], "none": []}
    for name, values in overlap.items():
        for seed in range(4):
            env, truth = small_case(name, seed, CaseConfig())
            d = env.data
            m = fit(LearnerConfig(), d.x_train, d.y_train)
            f = discover(env.search[0], errors(m, *env.search), d.x_deploy,
                         errors(m, d.x_deploy, d.y_deploy))[0]
            a, b = f.where.mask(truth.x_final), truth.where.mask(truth.x_final)
            values.append((a & b).sum() / (a | b).sum())
    assert np.mean(overlap["label_systematic"]) > 0.7
    assert np.mean(overlap["none"]) < 0.4


def test_holm_matches_hand_computation():
    np.testing.assert_allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


def test_vectorised_counts_match_direct_evaluation():
    rng = np.random.default_rng(3)
    x, e, _ = _planted(rng, 800)
    for where, lift in search_slices(x, e):
        m = where.mask(x)
        assert lift == pytest.approx(e[m].mean() - e[~m].mean())


@pytest.mark.parametrize("bad", [np.zeros(3), np.zeros(0)])
def test_mismatched_or_empty_input_is_rejected(bad):
    with pytest.raises(ValueError):
        search_slices(np.zeros((len(bad) and 5, 2)), bad)


def test_unknown_operator_is_rejected():
    with pytest.raises(ValueError):
        Condition(0, "<", 1.0)


def test_slice_describes_itself():
    assert Slice((Condition(0, ">", 1.0),)).describe() == "x0 > 1.000"
