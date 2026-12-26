"""Reference-conditioned failure-slice discovery.

This is an experimental alternative to :mod:`empirica.discovery`, not a replacement.
Reference errors must be out-of-fold estimates from the same learner recipe, or
scores from a genuinely held-out cohort evaluated by the frozen predictor. The
reference-risk regressor is fitted only on reference rows; deployment rows are
split before slice search.
A positive result is an excess-risk association, not a causal effect.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import t, ttest_ind
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from empirica.learner import Learner, errors, fit
from empirica.types import Condition, FloatArray, IntArray, Slice


@dataclass(frozen=True)
class ExcessConfig:
    """Controls for the experimental reference-conditioned estimator."""

    n_thresholds: int = 9
    min_support: float = 0.05
    max_support: float = 0.40
    max_candidates: int = 3
    max_overlap: float = 0.5
    alpha: float = 0.05
    min_reference_coverage: float = 0.90
    min_reference_count: int = 20
    min_confirm_count: int = 20
    max_features: int = 60
    random_state: int = 0


@dataclass(frozen=True)
class ExcessFinding:
    """A candidate slice with separate search and confirmation evidence."""

    where: Slice
    search_excess: float
    confirm_excess: float
    confirm_lower: float
    confirm_n: int
    reference_coverage: float
    p_value: float
    p_adjusted: float
    confirmed: bool


def _holm(p_values: FloatArray) -> FloatArray:
    if len(p_values) == 0:
        return np.asarray([], dtype=float)
    order = np.argsort(p_values)
    adjusted = np.minimum(
        np.maximum.accumulate((len(p_values) - np.arange(len(p_values))) * p_values[order]),
        1.0,
    )
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def _reference_coverage(x_reference: FloatArray, x_query: FloatArray) -> float:
    """Fraction of query rows within the 95th percentile reference LOO-neighbour radius."""
    scaler = StandardScaler().fit(x_reference)
    reference = scaler.transform(x_reference)
    query = scaler.transform(x_query)
    neighbours = NearestNeighbors(n_neighbors=2).fit(reference)
    reference_distances = neighbours.kneighbors(reference, return_distance=True)[0][:, 1]
    radius = float(np.quantile(reference_distances, 0.95))
    query_distances = NearestNeighbors(n_neighbors=1).fit(reference).kneighbors(
        query, return_distance=True
    )[0][:, 0]
    coverage = float(np.mean(query_distances <= radius))
    return coverage


def _candidate_slices(
    x: FloatArray, residual: FloatArray, config: ExcessConfig
) -> list[tuple[Slice, float]]:
    """Search one- and two-condition slices using excess-error t statistics."""
    n_features = x.shape[1]
    feature_ids = list(range(n_features))
    if n_features > config.max_features:
        # Screen features using their strongest single-condition excess score.
        single_scores: list[tuple[float, int]] = []
        for feature in feature_ids:
            thresholds = np.unique(
                np.quantile(x[:, feature], np.linspace(0.1, 0.9, config.n_thresholds))
            )
            best = 0.0
            for threshold in thresholds:
                for op in (">", "<="):
                    mask = x[:, feature] > threshold if op == ">" else x[:, feature] <= threshold
                    if config.min_support <= mask.mean() <= config.max_support:
                        n_in = int(mask.sum())
                        if n_in >= 2:
                            se = residual[mask].std(ddof=1) / np.sqrt(n_in)
                            if se > 0:
                                best = max(best, float(residual[mask].mean() / se))
            single_scores.append((best, feature))
        feature_ids = [j for _, j in sorted(single_scores, reverse=True)[: config.max_features]]

    conditions: list[Condition] = []
    for feature in feature_ids:
        thresholds = np.unique(
            np.quantile(x[:, feature], np.linspace(0.1, 0.9, config.n_thresholds))
        )
        for threshold in thresholds:
            conditions.extend((
                Condition(feature, ">", float(threshold)),
                Condition(feature, "<=", float(threshold)),
            ))
    masks = np.column_stack([condition.mask(x) for condition in conditions])
    numeric = masks.astype(float)
    counts = numeric.T @ numeric
    total_n = len(residual)
    condition_features = np.asarray([condition.feature for condition in conditions])

    ranked: list[tuple[float, Slice, float, np.ndarray]] = []
    for i in range(len(conditions)):
        for j in range(i, len(conditions)):
            if i != j and condition_features[i] == condition_features[j]:
                continue
            count = counts[i, j] if i != j else counts[i, i]
            support = count / total_n
            if not config.min_support <= support <= config.max_support:
                continue
            mask = masks[:, i] & masks[:, j] if i != j else masks[:, i]
            n_in = int(mask.sum())
            if n_in < 2:
                continue
            mean_in = float(residual[mask].mean())
            se = float(residual[mask].std(ddof=1) / np.sqrt(n_in))
            if not np.isfinite(se) or se <= 0:
                continue
            statistic = mean_in / se
            if statistic <= 0:
                continue
            members = (conditions[i],) if i == j else (conditions[i], conditions[j])
            ranked.append((float(statistic), Slice(members), mean_in, mask))

    ranked.sort(key=lambda item: item[0], reverse=True)
    chosen: list[tuple[Slice, float]] = []
    chosen_masks: list[np.ndarray] = []
    for _, where, lift, mask in ranked:
        if any(
            float((mask & prior).sum() / max((mask | prior).sum(), 1)) > config.max_overlap
            for prior in chosen_masks
        ):
            continue
        chosen.append((where, lift))
        chosen_masks.append(mask)
        if len(chosen) >= config.max_candidates:
            break
    return chosen


def discover_excess(
    x_reference: FloatArray,
    error_reference_oof: FloatArray,
    x_search: FloatArray,
    error_search: FloatArray,
    x_confirm: FloatArray,
    error_confirm: FloatArray,
    config: ExcessConfig | None = None,
) -> list[ExcessFinding]:
    """Find regions whose deployment error exceeds estimated historical risk.

    The historical cohort is split into a risk-model training partition and an independent
    residual-validation partition. Candidate slices are selected using deployment-search
    labels and model predictions only. Confirmation compares deployment residuals with the
    independent historical validation residuals for the same candidate, not with zero. This
    makes the historical baseline's sampling variance visible and avoids reusing the same
    historical error labels for model fitting and the confirmatory reference comparison.

    Search and confirmation deployment partitions must be disjoint and fixed before this call.
    """
    config = config or ExcessConfig()
    arrays = (
        (x_reference, error_reference_oof),
        (x_search, error_search),
        (x_confirm, error_confirm),
    )
    for x, error in arrays:
        if x.ndim != 2 or error.ndim != 1 or len(x) != len(error):
            raise ValueError("each feature matrix must be 2D and match its 1D error vector")
        if len(x) < 10 or not np.isfinite(x).all() or not np.isfinite(error).all():
            raise ValueError("inputs must contain at least 10 finite rows")
        if x.shape[1] < 1:
            raise ValueError("feature matrices must contain at least one feature")
        if not np.isin(error, (0.0, 1.0)).all():
            raise ValueError("error values must be binary (0 or 1)")
    if x_reference.shape[1] != x_search.shape[1] or x_reference.shape[1] != x_confirm.shape[1]:
        raise ValueError("reference, search and confirmation schemas must match")
    if len(x_reference) < 40:
        raise ValueError("reference cohort must contain at least 40 rows")
    if not 0 < config.alpha < 1 or not 0 < config.min_reference_coverage <= 1:
        raise ValueError("alpha and minimum reference coverage must be in (0, 1]")
    if not 0 <= config.max_overlap <= 1:
        raise ValueError("maximum candidate overlap must be in [0, 1]")
    if not 0 < config.min_support < config.max_support < 1:
        raise ValueError("support bounds must satisfy 0 < min < max < 1")
    if config.max_candidates < 1 or config.n_thresholds < 2 or config.max_features < 1:
        raise ValueError("candidate, threshold and feature limits must be positive")
    if config.min_reference_count < 2 or config.min_confirm_count < 2:
        raise ValueError("minimum reference and confirmation counts must be at least 2")

    # Fit the historical risk model on one partition and reserve the other for an
    # independent residual baseline used only at confirmation time.
    reference_rows = np.random.default_rng(config.random_state).permutation(len(x_reference))
    fit_count = round(2 * len(reference_rows) / 3)
    fit_rows, validation_rows = reference_rows[:fit_count], reference_rows[fit_count:]
    if len(fit_rows) < 20 or len(validation_rows) < 10:
        raise ValueError("reference cohort is too small for fit and residual-validation splits")

    reference_model = HistGradientBoostingRegressor(
        max_iter=100, max_leaf_nodes=15, min_samples_leaf=20,
        random_state=config.random_state,
    ).fit(x_reference[fit_rows], error_reference_oof[fit_rows])
    expected_search = np.clip(reference_model.predict(x_search), 0, 1)
    expected_confirm = np.clip(reference_model.predict(x_confirm), 0, 1)
    expected_reference_validation = np.clip(
        reference_model.predict(x_reference[validation_rows]), 0, 1
    )
    residual_search = error_search - expected_search
    residual_confirm = error_confirm - expected_confirm
    residual_reference_validation = (
        error_reference_oof[validation_rows] - expected_reference_validation
    )

    candidates = _candidate_slices(x_search, residual_search, config)
    if not candidates:
        return []
    raw: list[tuple[Slice, float, float, float, int, float, float]] = []
    for where, search_lift in candidates:
        mask_confirm = where.mask(x_confirm)
        mask_reference_fit = where.mask(x_reference[fit_rows])
        mask_reference_validation = where.mask(x_reference[validation_rows])
        n_confirm = int(mask_confirm.sum())
        n_reference_fit = int(mask_reference_fit.sum())
        n_reference_validation = int(mask_reference_validation.sum())
        if (
            n_confirm < config.min_confirm_count
            or n_reference_fit < config.min_reference_count
            or n_reference_validation < config.min_reference_count
        ):
            raw.append((where, search_lift, 0.0, -1.0, n_confirm, 0.0, 1.0))
            continue
        coverage = _reference_coverage(x_reference, x_confirm[mask_confirm])
        if coverage < config.min_reference_coverage:
            raw.append((where, search_lift, 0.0, -1.0, n_confirm, coverage, 1.0))
            continue

        deployment_residual = residual_confirm[mask_confirm]
        reference_residual = residual_reference_validation[mask_reference_validation]
        test = ttest_ind(
            deployment_residual, reference_residual,
            equal_var=False, alternative="greater",
        )
        deploy_variance = float(deployment_residual.var(ddof=1) / len(deployment_residual))
        reference_variance = float(reference_residual.var(ddof=1) / len(reference_residual))
        variance = deploy_variance + reference_variance
        excess = float(deployment_residual.mean() - reference_residual.mean())
        if not np.isfinite(variance) or variance <= 0:
            lower, p_value = -1.0, 1.0
        else:
            denominator = (
                deploy_variance**2 / max(len(deployment_residual) - 1, 1)
                + reference_variance**2 / max(len(reference_residual) - 1, 1)
            )
            degrees = variance**2 / denominator if denominator > 0 else 1.0
            critical = float(t.ppf(1 - config.alpha / config.max_candidates, degrees))
            lower = float(excess - critical * np.sqrt(variance))
            p_value = float(test.pvalue) if np.isfinite(test.pvalue) else 1.0
        raw.append((where, search_lift, excess, lower, n_confirm, coverage, p_value))

    adjusted = _holm(np.asarray([item[-1] for item in raw], dtype=float))
    return [
        ExcessFinding(
            where=item[0], search_excess=item[1], confirm_excess=item[2], confirm_lower=item[3],
            confirm_n=item[4], reference_coverage=item[5], p_value=item[6],
            p_adjusted=float(q),
            confirmed=bool(q <= config.alpha and item[3] > 0
                           and item[5] >= config.min_reference_coverage),
        )
        for item, q in zip(raw, adjusted, strict=True)
    ]


def out_of_fold_reference_errors(
    learner: Learner,
    x_reference: FloatArray,
    y_reference: IntArray,
    n_splits: int = 5,
    random_state: int = 0,
) -> FloatArray:
    """Estimate historical error with fold-held-out fits of the same learner recipe.

    Each row is scored only by a model that did not train on that row. This estimates the
    reference risk of the training procedure, not the in-sample error of a final model fitted
    on every reference row. For an exact frozen-model baseline, use a genuinely held-out
    historical cohort scored by that frozen model instead.
    """
    if x_reference.ndim != 2 or y_reference.ndim != 1 or len(x_reference) != len(y_reference):
        raise ValueError("reference features and labels must have matching 2D/1D shapes")
    if len(x_reference) < n_splits or n_splits < 2:
        raise ValueError("n_splits must be at least 2 and no greater than the row count")
    _, counts = np.unique(y_reference, return_counts=True)
    if len(counts) != 2 or int(counts.min()) < n_splits:
        raise ValueError("each binary class must contain at least n_splits rows")

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    result = np.empty(len(y_reference), dtype=np.float64)
    for train_rows, held_out_rows in splitter.split(x_reference, y_reference):
        model = fit(learner, x_reference[train_rows], y_reference[train_rows])
        result[held_out_rows] = errors(
            model, x_reference[held_out_rows], y_reference[held_out_rows]
        )
    return result
