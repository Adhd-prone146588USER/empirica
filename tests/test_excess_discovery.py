import numpy as np
import pytest

from empirica.excess_discovery import ExcessConfig, discover_excess


def _data(seed=17, n=5000):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    # A subgroup is historically hard, but it remains equally hard at deployment.
    error = (rng.random(n) < (0.08 + 0.48 * (x[:, 0] > 1.0))).astype(float)
    return x, error


def test_historically_hard_subgroup_is_not_a_new_failure():
    x_ref, e_ref = _data(1)
    x_search, e_search = _data(2)
    x_confirm, e_confirm = _data(3)
    findings = discover_excess(
        x_ref, e_ref, x_search, e_search, x_confirm, e_confirm,
        ExcessConfig(n_thresholds=7, min_support=0.05, max_support=0.4),
    )
    assert not any(f.confirmed for f in findings)


def test_new_excess_error_in_supported_region_is_detected():
    x_ref, e_ref = _data(4)
    x_search, e_search = _data(5)
    x_confirm, e_confirm = _data(6)
    rng_search = np.random.default_rng(105)
    rng_confirm = np.random.default_rng(106)
    region_search = x_search[:, 1] > 1.0
    region_confirm = x_confirm[:, 1] > 1.0
    e_search = np.maximum(
        e_search,
        (rng_search.random(len(e_search)) < 0.45 * region_search).astype(float),
    )
    e_confirm = np.maximum(
        e_confirm,
        (rng_confirm.random(len(e_confirm)) < 0.45 * region_confirm).astype(float),
    )
    findings = discover_excess(
        x_ref, e_ref, x_search, e_search, x_confirm, e_confirm,
        ExcessConfig(n_thresholds=7, min_support=0.05, max_support=0.4),
    )
    assert any(f.confirmed and f.confirm_excess > 0 for f in findings)


def test_uniform_deployment_excess_is_tested_against_reference_not_complement():
    x_ref, e_ref = _data(14)
    x_search, e_search = _data(15)
    x_confirm, e_confirm = _data(16)
    rng_search = np.random.default_rng(115)
    rng_confirm = np.random.default_rng(116)
    e_search = np.maximum(
        e_search, (rng_search.random(len(e_search)) < 0.35).astype(float)
    )
    e_confirm = np.maximum(
        e_confirm, (rng_confirm.random(len(e_confirm)) < 0.35).astype(float)
    )
    findings = discover_excess(
        x_ref, e_ref, x_search, e_search, x_confirm, e_confirm,
        ExcessConfig(n_thresholds=7, min_support=0.05, max_support=0.4),
    )
    assert any(f.confirmed and f.confirm_excess > 0 for f in findings)


def test_rejects_invalid_error_values():
    x_ref, e_ref = _data(7, 100)
    x_search, e_search = _data(8, 100)
    x_confirm, e_confirm = _data(9, 100)
    e_ref[0] = 2
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        discover_excess(x_ref, e_ref, x_search, e_search, x_confirm, e_confirm)


def test_rejects_fractional_error_values():
    x_ref, e_ref = _data(70, 100)
    x_search, e_search = _data(71, 100)
    x_confirm, e_confirm = _data(72, 100)
    e_ref[0] = 0.5
    with pytest.raises(ValueError, match="binary"):
        discover_excess(x_ref, e_ref, x_search, e_search, x_confirm, e_confirm)


def test_rejects_invalid_candidate_overlap():
    x_ref, e_ref = _data(73, 100)
    x_search, e_search = _data(74, 100)
    x_confirm, e_confirm = _data(75, 100)
    with pytest.raises(ValueError, match="overlap"):
        discover_excess(
            x_ref, e_ref, x_search, e_search, x_confirm, e_confirm,
            ExcessConfig(max_overlap=1.1),
        )


def test_rejects_mismatched_feature_schema():
    x_ref, e_ref = _data(10, 100)
    x_search, e_search = _data(11, 100)
    x_confirm, e_confirm = _data(12, 100)
    with pytest.raises(ValueError, match="schemas must match"):
        discover_excess(x_ref, e_ref, x_search[:, :3], e_search,
                        x_confirm, e_confirm)


def test_out_of_fold_reference_errors_score_each_row_once_without_training_on_it():
    from empirica.excess_discovery import out_of_fold_reference_errors
    from empirica.learner import LogisticConfig

    rng = np.random.default_rng(20)
    x = rng.normal(size=(500, 4))
    y = (x[:, 0] - 0.4 * x[:, 1] + rng.normal(size=500) > 0).astype(int)
    first = out_of_fold_reference_errors(LogisticConfig(), x, y, n_splits=5, random_state=9)
    second = out_of_fold_reference_errors(LogisticConfig(), x, y, n_splits=5, random_state=9)
    np.testing.assert_array_equal(first, second)
    assert set(np.unique(first)) <= {0.0, 1.0}


def test_out_of_fold_reference_errors_reject_rare_class():
    from empirica.excess_discovery import out_of_fold_reference_errors
    from empirica.learner import LogisticConfig

    x = np.arange(40, dtype=float).reshape(20, 2)
    y = np.array([0] * 18 + [1] * 2)
    with pytest.raises(ValueError, match="each binary class"):
        out_of_fold_reference_errors(LogisticConfig(), x, y, n_splits=5)
