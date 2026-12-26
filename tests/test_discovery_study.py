import numpy as np

import empirica.benchmark.discovery_study as study
from empirica.types import Condition, Slice


def test_heuristic_baselines_select_only_from_search_rows(monkeypatch):
    x_search = np.arange(120, dtype=float).reshape(60, 2)
    err_search = (x_search[:, 0] > 30).astype(float)
    x_confirm = np.full((60, 2), 999.0)
    err_confirm = np.zeros(60)
    candidate = (Slice((Condition(0, ">", 30.0),)), 0.5)
    observed = []

    def fake_search(x, err):
        observed.append((x.copy(), err.copy()))
        return candidate

    monkeypatch.setattr(study, "v01_scanner", fake_search)
    monkeypatch.setattr(study, "error_tree", fake_search)
    monkeypatch.setattr(study, "sliceline_score", fake_search)

    findings = study._heuristic_baselines(
        x_search, err_search, x_confirm, err_confirm
    )

    assert len(observed) == 3
    for seen_x, seen_err in observed:
        np.testing.assert_array_equal(seen_x, x_search)
        np.testing.assert_array_equal(seen_err, err_search)
    assert all(value is None for value in findings.values())


def test_heuristic_candidate_requires_independent_confirmation():
    rng = np.random.default_rng(81)
    x_confirm = rng.normal(size=(1000, 2))
    region = x_confirm[:, 0] > 0.8
    err_confirm = np.zeros(len(x_confirm), dtype=float)
    err_confirm[region] = 1.0
    candidate = (Slice((Condition(0, ">", 0.8),)), 0.1)

    confirmed = study._confirm_candidate(candidate, x_confirm, err_confirm)
    assert confirmed is not None
    assert confirmed[1] > 0

    null = study._confirm_candidate(candidate, x_confirm, np.zeros(len(x_confirm)))
    assert null is None


def test_reference_cohort_errors_come_from_the_same_frozen_predictor():
    from empirica.learner import errors

    rng = np.random.default_rng(82)
    x_train = rng.normal(size=(1100, 4))
    y_train = (x_train[:, 0] - 0.3 * x_train[:, 1]
               + rng.normal(size=1100) > 0).astype(int)
    model, x_reference, y_reference, observed = study._fit_reference_cohort(
        x_train, y_train, seed=82
    )

    expected = errors(model, x_reference, y_reference)
    np.testing.assert_array_equal(observed, expected)
    assert len(x_reference) == 275
