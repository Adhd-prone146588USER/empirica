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



def test_no_fault_summary_reports_false_alarms_not_iou():
    rows = [
        {"method": study.METHODS[0], "found": True},
        {"method": study.METHODS[0], "found": False},
        {"method": study.METHODS[1], "found": False},
    ]
    summary = study._no_fault_alarm_summary(study.pd.DataFrame(rows))
    assert summary[study.METHODS[0]] == {
        "runs": 2, "false_alarms": 1, "false_alarm_rate": 0.5
    }
    assert summary[study.METHODS[1]] == {
        "runs": 1, "false_alarms": 0, "false_alarm_rate": 0.0
    }
    assert summary[study.METHODS[2]] == {
        "runs": 0, "false_alarms": 0, "false_alarm_rate": 0.0
    }


def test_historically_hard_control_has_same_conditional_risk_in_all_partitions():
    rng = np.random.default_rng(840)
    x_reference, e_reference = study._hard_subgroup_cohort(rng, 30000, "reference")
    x_search, e_search = study._hard_subgroup_cohort(rng, 30000, "search")
    x_confirm, e_confirm = study._hard_subgroup_cohort(rng, 30000, "confirm")

    for threshold in (False, True):
        rates = [
            errors[x[:, 0] > 1.0].mean() if threshold
            else errors[x[:, 0] <= 1.0].mean()
            for x, errors in (
                (x_reference, e_reference), (x_search, e_search), (x_confirm, e_confirm)
            )
        ]
        assert max(rates) - min(rates) < 0.03


def test_covariate_shift_control_changes_x_distribution_not_conditional_risk():
    rng = np.random.default_rng(841)
    x_reference, e_reference = study._shifted_risk_cohort(rng, 30000, "reference")
    x_deploy, e_deploy = study._shifted_risk_cohort(rng, 30000, "confirm")

    assert x_deploy[:, 0].mean() - x_reference[:, 0].mean() > 0.5
    for threshold in (False, True):
        ref = e_reference[x_reference[:, 0] > 1.0].mean() if threshold else (
            e_reference[x_reference[:, 0] <= 1.0].mean()
        )
        deploy = e_deploy[x_deploy[:, 0] > 1.0].mean() if threshold else (
            e_deploy[x_deploy[:, 0] <= 1.0].mean()
        )
        assert abs(ref - deploy) < 0.03



def test_discovery_cli_accepts_separate_no_fault_seed_range():
    from empirica.cli import build_parser

    args = build_parser().parse_args([
        "discovery", "--seeds", "1400-1404", "--no-fault-seeds", "1500-1519",
        "--output", "artifacts/discovery-study.json",
    ])
    assert args.seeds == tuple(range(1400, 1405))
    assert args.no_fault_seeds == tuple(range(1500, 1520))
