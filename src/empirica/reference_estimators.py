"""Alternative reference-conditioned estimators A and C.

Estimator A uses density-ratio weighting from a domain classifier fitted to X only.
Estimator C compares deployment errors with a held-out historical rate in coarse,
reference-defined one- and two-feature cells. Both split reference error labels so
the same historical labels are not used for both candidate selection and confirmation.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from scipy.stats import t, ttest_ind
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from empirica.excess_discovery import ExcessConfig, ExcessFinding, _holm, _reference_coverage
from empirica.types import Condition, FloatArray, Slice


@dataclass(frozen=True)
class MatchedConfig(ExcessConfig):
    """Estimator A: density-ratio matched reference error rates."""

    max_density_weight: float = 10.0
    min_reference_ess: float = 20.0


@dataclass(frozen=True)
class CoarsenedConfig(ExcessConfig):
    """Estimator C: reference-defined coarse subgroup error rates."""

    n_bins: int = 4
    min_cell_count: int = 20


Candidate = tuple[Slice, float, float]


def _validate(
    x_reference: FloatArray,
    error_reference: FloatArray,
    x_search: FloatArray,
    error_search: FloatArray,
    x_confirm: FloatArray,
    error_confirm: FloatArray,
    config: ExcessConfig,
) -> None:
    for x, error in (
        (x_reference, error_reference),
        (x_search, error_search),
        (x_confirm, error_confirm),
    ):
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
    if not 0 < config.alpha < 1 or not 0 < config.min_reference_coverage <= 1:
        raise ValueError("alpha and minimum reference coverage must be in (0, 1]")
    if not 0 <= config.max_overlap <= 1:
        raise ValueError("maximum candidate overlap must be in [0, 1]")
    if not 0 < config.min_support < config.max_support < 1:
        raise ValueError("support bounds must satisfy 0 < min < max < 1")
    if config.max_candidates < 1 or config.n_thresholds < 2 or config.max_features < 1:
        raise ValueError("candidate, threshold and feature limits must be positive")


def _split_reference(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if n < 40:
        raise ValueError("reference cohort must contain at least 40 rows")
    order = np.random.default_rng(seed).permutation(n)
    midpoint = n // 2
    return np.sort(order[:midpoint]), np.sort(order[midpoint:])


def _density_ratio_weights(
    x_reference: FloatArray,
    x_search: FloatArray,
    max_weight: float,
) -> FloatArray:
    """Estimate q(X)/p(X) from an X-only reference-vs-deployment classifier."""
    n_reference, n_deployment = len(x_reference), len(x_search)
    x_domain = np.vstack([x_reference, x_search])
    domain = np.concatenate([
        np.zeros(n_reference, dtype=np.int64),
        np.ones(n_deployment, dtype=np.int64),
    ])
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs"),
    )
    classifier.fit(x_domain, domain)
    probability = np.clip(classifier.predict_proba(x_reference)[:, 1], 1e-4, 1 - 1e-4)
    odds = probability / (1 - probability) * (n_reference / n_deployment)
    weights = np.clip(odds, 1.0 / max_weight, max_weight)
    weights /= float(weights.mean())
    return np.asarray(weights, dtype=np.float64)


def _weighted_rate(error: FloatArray, weight: FloatArray) -> tuple[float, float, float]:
    """Return weighted mean, estimated variance of that mean, and effective sample size."""
    total = float(weight.sum())
    if len(error) == 0 or total <= 0:
        return 0.0, float("inf"), 0.0
    normalized = weight / total
    mean = float(normalized @ error)
    squared_weight = float(normalized @ normalized)
    variance_mean = float(
        np.sum(normalized**2 * (error - mean) ** 2) / max(1.0 - squared_weight, 1e-9)
    )
    effective_n = 1.0 / squared_weight
    return mean, variance_mean, effective_n


def _difference_test(
    deployment_error: FloatArray,
    reference_error: FloatArray,
    reference_weight: FloatArray | None = None,
    alpha: float = 0.05,
    family_size: int = 1,
) -> tuple[float, float, float, float]:
    """Welch-style one-sided test and simultaneous lower bound for two independent rates."""
    n_deploy = len(deployment_error)
    if reference_weight is None:
        n_reference = len(reference_error)
        if n_deploy < 2 or n_reference < 2:
            return 0.0, -1.0, 1.0, 0.0
        deploy_mean = float(deployment_error.mean())
        reference_mean = float(reference_error.mean())
        deploy_var = float(deployment_error.var(ddof=1) / n_deploy)
        reference_var = float(reference_error.var(ddof=1) / n_reference)
        reference_eff = float(n_reference)
    else:
        if n_deploy < 2:
            return 0.0, -1.0, 1.0, 0.0
        deploy_mean = float(deployment_error.mean())
        reference_mean, reference_var, reference_eff = _weighted_rate(
            reference_error, reference_weight
        )
        deploy_var = float(deployment_error.var(ddof=1) / n_deploy)
        if reference_eff < 2:
            return deploy_mean - reference_mean, -1.0, 1.0, reference_eff
    excess = deploy_mean - reference_mean
    variance = deploy_var + reference_var
    if not np.isfinite(variance) or variance <= 0:
        return excess, -1.0, 1.0, reference_eff
    denominator = (
        deploy_var**2 / max(n_deploy - 1, 1)
        + reference_var**2 / max(reference_eff - 1, 1)
    )
    degrees = variance**2 / denominator if denominator > 0 else 1.0
    statistic = excess / np.sqrt(variance)
    p_value = float(t.sf(statistic, degrees))
    critical = float(t.ppf(1 - alpha / family_size, degrees))
    lower = float(excess - critical * np.sqrt(variance))
    return excess, lower, p_value, reference_eff


def _threshold_candidates(
    x: FloatArray, config: ExcessConfig
) -> list[tuple[Slice, np.ndarray]]:
    conditions: list[Condition] = []
    feature_ids: list[int] = list(range(x.shape[1]))
    if x.shape[1] > config.max_features:
        variances = np.var(x, axis=0)
        feature_ids = np.argsort(variances)[-config.max_features:].tolist()
    for feature in feature_ids:
        thresholds = np.unique(
            np.quantile(x[:, feature], np.linspace(0.1, 0.9, config.n_thresholds))
        )
        for threshold in thresholds:
            conditions.extend((
                Condition(int(feature), ">", float(threshold)),
                Condition(int(feature), "<=", float(threshold)),
            ))
    masks = np.column_stack([condition.mask(x) for condition in conditions])
    result: list[tuple[Slice, np.ndarray]] = [
        (Slice((condition,)), masks[:, index])
        for index, condition in enumerate(conditions)
    ]
    for left, right in combinations(range(len(conditions)), 2):
        if conditions[left].feature == conditions[right].feature:
            continue
        result.append((
            Slice((conditions[left], conditions[right])),
            masks[:, left] & masks[:, right],
        ))
    return result


def _select_candidates(
    candidates: list[tuple[Slice, np.ndarray, float, float]],
    config: ExcessConfig,
) -> list[Candidate]:
    candidates.sort(key=lambda item: item[3], reverse=True)
    selected: list[Candidate] = []
    selected_masks: list[np.ndarray] = []
    for where, mask, excess, score in candidates:
        if score <= 0:
            continue
        if any(
            float((mask & prior).sum() / max((mask | prior).sum(), 1)) > config.max_overlap
            for prior in selected_masks
        ):
            continue
        selected.append((where, excess, score))
        selected_masks.append(mask)
        if len(selected) >= config.max_candidates:
            break
    return selected


def discover_matched_reference(
    x_reference: FloatArray,
    error_reference: FloatArray,
    x_search: FloatArray,
    error_search: FloatArray,
    x_confirm: FloatArray,
    error_confirm: FloatArray,
    config: MatchedConfig | None = None,
) -> list[ExcessFinding]:
    """Estimator A: match reference errors to deployment covariates with density-ratio weights.

    The domain classifier uses only X. Historical error labels are split into independent
    selection-baseline and confirmation-baseline halves. Confirmation labels are untouched
    until candidates selected on deployment-search rows have been frozen.
    """
    config = config or MatchedConfig()
    _validate(
        x_reference, error_reference, x_search, error_search, x_confirm, error_confirm, config
    )
    if (
        not np.isfinite(config.max_density_weight)
        or config.max_density_weight <= 1
        or not np.isfinite(config.min_reference_ess)
        or config.min_reference_ess < 2
    ):
        raise ValueError("density weight cap must exceed 1 and minimum reference ESS must be >= 2")
    fit_rows, confirm_rows = _split_reference(len(x_reference), config.random_state)
    weights = _density_ratio_weights(x_reference, x_search, config.max_density_weight)
    ref_fit_error = error_reference[fit_rows]
    ref_confirm_error = error_reference[confirm_rows]
    ref_fit_weight = weights[fit_rows]
    ref_confirm_weight = weights[confirm_rows]

    ranked: list[tuple[Slice, np.ndarray, float, float]] = []
    for where, mask_search in _threshold_candidates(x_search, config):
        support = float(mask_search.mean())
        if not config.min_support <= support <= config.max_support:
            continue
        mask_ref_fit = where.mask(x_reference[fit_rows])
        mean_ref, var_ref, ess = _weighted_rate(
            ref_fit_error[mask_ref_fit], ref_fit_weight[mask_ref_fit]
        )
        n_search = int(mask_search.sum())
        if n_search < 10 or ess < config.min_reference_ess:
            continue
        deployment_error = error_search[mask_search]
        mean_deploy = float(deployment_error.mean())
        var_deploy = float(deployment_error.var(ddof=1) / len(deployment_error))
        excess = mean_deploy - mean_ref
        variance = var_deploy + var_ref
        if not np.isfinite(variance) or variance <= 0 or excess <= 0:
            continue
        ranked.append((where, mask_search, excess, float(excess / np.sqrt(variance))))
    selected = _select_candidates(ranked, config)

    raw: list[tuple[Slice, float, float, int, float, float, float]] = []
    for where, search_excess, _ in selected:
        mask_confirm = where.mask(x_confirm)
        if int(mask_confirm.sum()) < 2:
            raw.append((where, search_excess, 0.0, int(mask_confirm.sum()), 0.0, -1.0, 1.0))
            continue
        coverage = _reference_coverage(x_reference, x_confirm[mask_confirm])
        mask_ref_confirm = where.mask(x_reference[confirm_rows])
        reference_weight = ref_confirm_weight[mask_ref_confirm]
        reference_error = ref_confirm_error[mask_ref_confirm]
        _, _, effective_n = _weighted_rate(reference_error, reference_weight)
        if coverage < config.min_reference_coverage or effective_n < config.min_reference_ess:
            raw.append((
                where, search_excess, 0.0, int(mask_confirm.sum()), coverage, -1.0, 1.0
            ))
            continue
        excess, lower, p_value, _ = _difference_test(
            error_confirm[mask_confirm], reference_error, reference_weight,
            config.alpha, config.max_candidates,
        )
        raw.append((where, search_excess, excess, int(mask_confirm.sum()),
                    coverage, lower, p_value))

    adjusted = _holm(np.asarray([item[-1] for item in raw], dtype=float))
    return [
        ExcessFinding(
            where=item[0], search_excess=item[1], confirm_excess=item[2],
            confirm_lower=item[5], confirm_n=item[3], reference_coverage=item[4],
            p_value=item[6], p_adjusted=float(q),
            confirmed=bool(q <= config.alpha and item[5] > 0
                           and item[4] >= config.min_reference_coverage),
        )
        for item, q in zip(raw, adjusted, strict=True)
    ]


def _bin_edges(x_reference: FloatArray, n_bins: int) -> list[np.ndarray]:
    quantiles = np.linspace(0, 1, n_bins + 1)
    return [np.unique(np.quantile(x_reference[:, feature], quantiles))
            for feature in range(x_reference.shape[1])]


def _bin_condition(feature: int, edges: np.ndarray, cell: int) -> tuple[Condition, ...]:
    n_cells = len(edges) - 1
    if cell == 0:
        return (Condition(feature, "<=", float(edges[1])),)
    if cell == n_cells - 1:
        return (Condition(feature, ">", float(edges[-2])),)
    return (
        Condition(feature, ">", float(edges[cell])),
        Condition(feature, "<=", float(edges[cell + 1])),
    )


def _coarsened_candidates(
    x_reference: FloatArray,
    x_reference_fit: FloatArray,
    error_reference_fit: FloatArray,
    x_search: FloatArray,
    error_search: FloatArray,
    config: CoarsenedConfig,
) -> list[tuple[Slice, np.ndarray, float, float]]:
    """Enumerate supported one- and two-feature cells defined from reference X quantiles."""
    edges = _bin_edges(x_reference, config.n_bins)
    per_feature_bins = [len(edge) - 1 for edge in edges]
    feature_pairs: list[tuple[int, ...]] = [
        (feature,) for feature in range(x_reference.shape[1])
    ]
    feature_pairs.extend(combinations(range(x_reference.shape[1]), 2))
    ranked: list[tuple[Slice, np.ndarray, float, float]] = []
    for features in feature_pairs:
        for cell in product(*(range(per_feature_bins[feature]) for feature in features)):
            conditions: list[Condition] = []
            for feature, cell_id in zip(features, cell, strict=True):
                if per_feature_bins[feature] < 2:
                    conditions = []
                    break
                conditions.extend(_bin_condition(feature, edges[feature], cell_id))
            if not conditions:
                continue
            where = Slice(tuple(conditions))
            search_mask = where.mask(x_search)
            support = float(search_mask.mean())
            if not config.min_support <= support <= config.max_support:
                continue
            reference_mask = where.mask(x_reference_fit)
            n_reference = int(reference_mask.sum())
            n_search = int(search_mask.sum())
            if n_reference < config.min_cell_count or n_search < 10:
                continue
            reference_rate = float(error_reference_fit[reference_mask].mean())
            search_error = error_search[search_mask]
            search_rate = float(search_error.mean())
            variance = (
                reference_rate * (1 - reference_rate) / n_reference
                + search_rate * (1 - search_rate) / n_search
            )
            excess = search_rate - reference_rate
            if variance <= 0 or excess <= 0:
                continue
            ranked.append((where, search_mask, excess, float(excess / np.sqrt(variance))))
    return ranked


def _coarse_cell_coverage(
    x_reference: FloatArray, x_query: FloatArray, where: Slice
) -> float:
    """Share of candidate rows inside the reference feature ranges for its cell dimensions."""
    if len(x_query) == 0:
        return 0.0
    supported = np.ones(len(x_query), dtype=bool)
    for feature in where.features:
        supported &= x_query[:, feature] >= float(x_reference[:, feature].min())
        supported &= x_query[:, feature] <= float(x_reference[:, feature].max())
    return float(supported.mean())


def discover_coarsened_reference(
    x_reference: FloatArray,
    error_reference: FloatArray,
    x_search: FloatArray,
    error_search: FloatArray,
    x_confirm: FloatArray,
    error_confirm: FloatArray,
    config: CoarsenedConfig | None = None,
) -> list[ExcessFinding]:
    """Estimator C: compare error rates in reference-defined coarsened subgroup cells.

    Quantile bins are formed from reference features only. One- and two-feature cells are
    predeclared before looking at deployment outcomes. Reference error labels are divided
    into separate selection and confirmation halves to prevent reusing a low historical
    realization chosen during search as the confirmation baseline.
    """
    config = config or CoarsenedConfig()
    _validate(
        x_reference, error_reference, x_search, error_search, x_confirm, error_confirm, config
    )
    if config.n_bins < 2 or config.min_cell_count < 5:
        raise ValueError("n_bins must be >= 2 and minimum cell count must be >= 5")
    fit_rows, confirm_rows = _split_reference(len(x_reference), config.random_state)
    fit_errors = error_reference[fit_rows]
    confirm_errors = error_reference[confirm_rows]
    x_ref_fit = x_reference[fit_rows]
    x_ref_confirm = x_reference[confirm_rows]
    ranked = _coarsened_candidates(
        x_reference, x_ref_fit, fit_errors, x_search, error_search, config
    )
    selected = _select_candidates(ranked, config)

    raw: list[tuple[Slice, float, float, int, float, float, float]] = []
    for where, search_excess, _ in selected:
        mask_confirm = where.mask(x_confirm)
        mask_ref_confirm = where.mask(x_ref_confirm)
        deploy_values = error_confirm[mask_confirm]
        reference_values = confirm_errors[mask_ref_confirm]
        n_deploy, n_reference = len(deploy_values), len(reference_values)
        coverage = _coarse_cell_coverage(
            x_reference, x_confirm[mask_confirm], where
        )
        if (
            n_deploy < 10
            or n_reference < config.min_cell_count
            or coverage < config.min_reference_coverage
        ):
            raw.append((where, search_excess, 0.0, n_deploy, coverage, -1.0, 1.0))
            continue
        test = ttest_ind(deploy_values, reference_values, equal_var=False, alternative="greater")
        deploy_var = float(deploy_values.var(ddof=1) / n_deploy)
        reference_var = float(reference_values.var(ddof=1) / n_reference)
        variance = deploy_var + reference_var
        if variance <= 0:
            lower, p_value = -1.0, 1.0
        else:
            denominator = (
                deploy_var**2 / max(n_deploy - 1, 1)
                + reference_var**2 / max(n_reference - 1, 1)
            )
            degrees = variance**2 / denominator if denominator > 0 else 1.0
            excess = float(deploy_values.mean() - reference_values.mean())
            lower = float(excess - t.ppf(1 - config.alpha / config.max_candidates, degrees)
                          * np.sqrt(variance))
            p_value = float(test.pvalue) if np.isfinite(test.pvalue) else 1.0
            raw.append((where, search_excess, excess, n_deploy, coverage, lower, p_value))
            continue
        raw.append((where, search_excess, 0.0, n_deploy, coverage, lower, p_value))

    adjusted = _holm(np.asarray([item[-1] for item in raw], dtype=float))
    return [
        ExcessFinding(
            where=item[0], search_excess=item[1], confirm_excess=item[2],
            confirm_lower=item[5], confirm_n=item[3], reference_coverage=item[4],
            p_value=item[6], p_adjusted=float(q),
            confirmed=bool(q <= config.alpha and item[5] > 0
                           and item[4] >= config.min_reference_coverage),
        )
        for item, q in zip(raw, adjusted, strict=True)
    ]
