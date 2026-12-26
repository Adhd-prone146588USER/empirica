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
                        other = ~mask
                        denom = np.sqrt(
                            residual[mask].var() / max(mask.sum(), 1)
                            + residual[other].var() / max(other.sum(), 1)
                        )
                        if denom > 0:
                            best = max(best, float(
                                (residual[mask].mean() - residual[other].mean()) / denom
                            ))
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
            outside = ~mask
            n_in, n_out = int(mask.sum()), int(outside.sum())
            if n_in < 2 or n_out < 2:
                continue
            mean_in, mean_out = float(residual[mask].mean()), float(residual[outside].mean())
            var_in, var_out = float(residual[mask].var()), float(residual[outside].var())
            se = np.sqrt(var_in / n_in + var_out / n_out)
            if not np.isfinite(se) or se <= 0:
                continue
            statistic = (mean_in - mean_out) / se
            if statistic <= 0:
                continue
            members = (conditions[i],) if i == j else (conditions[i], conditions[j])
            ranked.append((float(statistic), Slice(members), mean_in - mean_out, mask))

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
    """Find regions whose deployment error exceeds their estimated historical risk.

    `error_reference_oof` must contain out-of-fold errors from the same learner recipe, or
    errors from a genuinely held-out reference cohort scored by the frozen predictor.
    Search and confirmation deployment partitions must be disjoint and fixed before this call.
    The reference model is never fitted on deployment labels. Candidates with inadequate
    reference support are returned as unconfirmed with p=1 rather than extrapolated.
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
        if np.any((error < 0) | (error > 1)):
            raise ValueError("error values must be in [0, 1]")
    if x_reference.shape[1] != x_search.shape[1] or x_reference.shape[1] != x_confirm.shape[1]:
        raise ValueError("reference, search and confirmation schemas must match")
    if not 0 < config.alpha < 1 or not 0 < config.min_reference_coverage <= 1:
        raise ValueError("alpha and minimum reference coverage must be in (0, 1]")
    if not 0 < config.min_support < config.max_support < 1:
        raise ValueError("support bounds must satisfy 0 < min < max < 1")
    if config.max_candidates < 1 or config.n_thresholds < 2 or config.max_features < 1:
        raise ValueError("candidate, threshold and feature limits must be positive")

    reference_model = HistGradientBoostingRegressor(
        max_iter=100, max_leaf_nodes=15, min_samples_leaf=20,
        random_state=config.random_state,
    ).fit(x_reference, error_reference_oof)
    expected_search = np.clip(reference_model.predict(x_search), 0, 1)
    expected_confirm = np.clip(reference_model.predict(x_confirm), 0, 1)
    residual_search = error_search - expected_search
    residual_confirm = error_confirm - expected_confirm

    candidates = _candidate_slices(x_search, residual_search, config)
    if not candidates:
        return []
    raw: list[tuple[Slice, float, float, float, int, float, float]] = []
    for where, search_lift in candidates:
        mask_confirm = where.mask(x_confirm)
        if mask_confirm.sum() < 2 or (~mask_confirm).sum() < 2:
            raw.append((where, search_lift, 0.0, -1.0, int(mask_confirm.sum()), 0.0, 1.0))
            continue
        coverage = _reference_coverage(
            x_reference, x_confirm[mask_confirm]
        )
        if coverage < config.min_reference_coverage:
            raw.append((where, search_lift, 0.0, -1.0, int(mask_confirm.sum()), coverage, 1.0))
            continue
        inside, outside = residual_confirm[mask_confirm], residual_confirm[~mask_confirm]
        test = ttest_ind(inside, outside, equal_var=False, alternative="greater")
        se = np.sqrt(inside.var() / len(inside) + outside.var() / len(outside))
        lift = float(inside.mean() - outside.mean())
        critical = float(t.ppf(1 - config.alpha, test.df))
        lower = float(lift - critical * se)
        p_value = float(test.pvalue) if np.isfinite(test.pvalue) else 1.0
        raw.append((where, search_lift, lift, lower, len(inside), coverage, p_value))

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
