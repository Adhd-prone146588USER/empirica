import numpy as np
import pytest

from empirica.excess_discovery import ExcessConfig, discover_excess
from empirica.reference_estimators import (
    CoarsenedConfig,
    MatchedConfig,
    _coarse_cell_coverage,
    _density_ratio_weights,
    discover_coarsened_reference,
    discover_matched_reference,
)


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


def test_estimator_b_abstains_when_candidate_has_too_few_reference_rows():
    x_ref, e_ref = _data(75, 1200)
    x_search, e_search = _data(76, 1000)
    x_confirm, e_confirm = _data(77, 1000)
    findings = discover_excess(
        x_ref, e_ref, x_search, e_search, x_confirm, e_confirm,
        ExcessConfig(
            n_thresholds=7, min_support=0.05, max_support=0.4,
            min_reference_count=500, min_confirm_count=20,
        ),
    )
    assert not any(f.confirmed for f in findings)


def test_rejects_invalid_error_values():
    x_ref, e_ref = _data(7, 100)
    x_search, e_search = _data(8, 100)
    x_confirm, e_confirm = _data(9, 100)
    e_ref[0] = 2
    with pytest.raises(ValueError, match="binary"):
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


def test_matched_estimator_density_ratio_weights_follow_covariate_shift():
    rng = np.random.default_rng(201)
    x_reference = rng.normal(size=(3000, 3))
    x_search = rng.normal(size=(3000, 3))
    x_search[:, 0] += 0.6

    weights = _density_ratio_weights(x_reference, x_search, max_weight=10.0)

    assert np.isclose(weights.mean(), 1.0)
    assert weights.max() <= 10.0
    assert np.corrcoef(weights, x_reference[:, 0])[0, 1] > 0.2


def test_matched_estimator_detects_new_excess_in_supported_region():
    x_ref, e_ref = _data(204)
    x_search, e_search = _data(205)
    x_confirm, e_confirm = _data(206)
    rng_search = np.random.default_rng(207)
    rng_confirm = np.random.default_rng(208)
    e_search = np.maximum(
        e_search, (rng_search.random(len(e_search)) < 0.55 * (x_search[:, 1] > 1.0))
    ).astype(float)
    e_confirm = np.maximum(
        e_confirm, (rng_confirm.random(len(e_confirm)) < 0.55 * (x_confirm[:, 1] > 1.0))
    ).astype(float)

    findings = discover_matched_reference(
        x_ref, e_ref, x_search, e_search, x_confirm, e_confirm,
        MatchedConfig(
            n_thresholds=7, min_support=0.05, max_support=0.4,
            min_reference_ess=10, min_reference_coverage=0.8,
        ),
    )

    assert any(f.confirmed and f.confirm_excess > 0 for f in findings)


def test_matched_estimator_does_not_flag_historically_hard_subgroup():
    x_ref, e_ref = _data(211)
    x_search, e_search = _data(212)
    x_confirm, e_confirm = _data(213)

    findings = discover_matched_reference(
        x_ref, e_ref, x_search, e_search, x_confirm, e_confirm,
        MatchedConfig(n_thresholds=7, min_support=0.05, max_support=0.4,
                      min_reference_ess=10, min_reference_coverage=0.8),
    )

    assert not any(f.confirmed for f in findings)


def test_coarsened_estimator_detects_new_excess_in_supported_cell():
    x_ref, e_ref = _data(214)
    x_search, e_search = _data(215)
    x_confirm, e_confirm = _data(216)
    rng_search = np.random.default_rng(217)
    rng_confirm = np.random.default_rng(218)
    e_search = np.maximum(
        e_search, (rng_search.random(len(e_search)) < 0.55 * (x_search[:, 1] > 1.0))
    ).astype(float)
    e_confirm = np.maximum(
        e_confirm, (rng_confirm.random(len(e_confirm)) < 0.55 * (x_confirm[:, 1] > 1.0))
    ).astype(float)

    findings = discover_coarsened_reference(
        x_ref, e_ref, x_search, e_search, x_confirm, e_confirm,
        CoarsenedConfig(n_bins=4, min_cell_count=20, min_support=0.05, max_support=0.4),
    )

    assert any(f.confirmed and f.confirm_excess > 0 for f in findings)


def test_coarsened_estimator_does_not_flag_historically_hard_subgroup():
    x_ref, e_ref = _data(221)
    x_search, e_search = _data(222)
    x_confirm, e_confirm = _data(223)

    findings = discover_coarsened_reference(
        x_ref, e_ref, x_search, e_search, x_confirm, e_confirm,
        CoarsenedConfig(n_bins=4, min_cell_count=20, min_support=0.05, max_support=0.4),
    )

    assert not any(f.confirmed for f in findings)


def test_matched_and_coarsened_estimators_require_disjoint_reference_sized_cohorts():
    x_ref, e_ref = _data(224, 30)
    x_search, e_search = _data(225, 100)
    x_confirm, e_confirm = _data(226, 100)

    with pytest.raises(ValueError, match="at least 40"):
        discover_matched_reference(x_ref, e_ref, x_search, e_search, x_confirm, e_confirm)
    with pytest.raises(ValueError, match="at least 40"):
        discover_coarsened_reference(x_ref, e_ref, x_search, e_search, x_confirm, e_confirm)


def test_coarsened_estimator_abstains_when_candidate_extrapolates_beyond_reference_range():
    x_reference, _ = _data(227, 1000)
    x_query = x_reference[:100].copy()
    x_query[:, 0] += 100.0
    from empirica.types import Condition, Slice

    candidate = Slice((Condition(0, ">", 0.5),))
    assert _coarse_cell_coverage(x_reference, x_query, candidate) == 0.0
