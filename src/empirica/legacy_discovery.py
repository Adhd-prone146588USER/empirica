"""Transparent low-order feature-slice discovery baseline."""

from __future__ import annotations

from itertools import combinations, product

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


def _candidate_thresholds(values: np.ndarray, max_thresholds: int = 17) -> np.ndarray:
    quantiles = np.linspace(0.10, 0.90, max_thresholds)
    return np.unique(np.quantile(values, quantiles))


def _bh_adjust(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg false-discovery-rate adjustment."""
    order = np.argsort(p_values)
    ranked = p_values[order] * len(p_values) / np.arange(1, len(p_values) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    q_values = np.empty_like(adjusted)
    q_values[order] = np.minimum(adjusted, 1.0)
    return q_values


def discover_error_slices(
    frame: pd.DataFrame,
    predictions: np.ndarray,
    *,
    target_col: str = "target",
    min_support: float = 0.03,
    max_features: int = 6,
    max_order: int = 2,
) -> pd.DataFrame:
    """Rank conjunctions of feature-threshold conditions with elevated error rates.

    This transparent baseline enumerates one- and two-feature slices, uses a one-sided
    Fisher exact test against the complement, and applies Benjamini-Hochberg correction
    across all tested slices. It is intentionally bounded; it is not the final research
    contribution.
    """
    if max_order < 1 or max_order > 2:
        raise ValueError("baseline supports max_order=1 or 2")
    y = frame[target_col].to_numpy()
    pred = np.asarray(predictions)
    if len(y) != len(pred):
        raise ValueError("predictions and frame must have the same number of rows")
    if len(y) == 0:
        raise ValueError("frame must not be empty")

    errors = (pred != y).astype(int)
    features = [c for c in frame.columns if c not in {target_col, "row_id"}][:max_features]
    thresholds = {f: _candidate_thresholds(frame[f].to_numpy()) for f in features}
    masks = {
        (f, op, float(t)): (frame[f].to_numpy() > t if op == ">" else frame[f].to_numpy() <= t)
        for f in features
        for t in thresholds[f]
        for op in (">", "<=")
    }

    rows: list[dict[str, object]] = []
    for order in range(1, max_order + 1):
        for feature_group in combinations(features, order):
            candidate_groups = [
                [(f, op, float(t)) for t in thresholds[f] for op in (">", "<=")]
                for f in feature_group
            ]
            for conditions in product(*candidate_groups):
                mask = np.logical_and.reduce([masks[c] for c in conditions])
                support = float(mask.mean())
                if support < min_support or support > 1.0 - min_support:
                    continue
                n_slice = int(mask.sum())
                n_rest = len(mask) - n_slice
                err_slice = int(errors[mask].sum())
                err_rest = int(errors[~mask].sum())
                rate_slice = err_slice / n_slice
                rate_rest = err_rest / n_rest
                table = [[err_slice, n_slice - err_slice], [err_rest, n_rest - err_rest]]
                p_value = float(fisher_exact(table, alternative="greater").pvalue)
                rows.append({
                    "conditions": [
                        {"feature": f, "operator": op, "threshold": t}
                        for f, op, t in conditions
                    ],
                    "order": order,
                    "support": support,
                    "n": n_slice,
                    "error_rate": rate_slice,
                    "complement_error_rate": rate_rest,
                    "error_rate_lift": rate_slice - rate_rest,
                    "p_value": p_value,
                })

    if not rows:
        return pd.DataFrame(columns=[
            "conditions", "order", "support", "n", "error_rate",
            "complement_error_rate", "error_rate_lift", "p_value", "q_value",
        ])
    result = pd.DataFrame(rows)
    result["q_value"] = _bh_adjust(result["p_value"].to_numpy())
    return result.sort_values(
        ["q_value", "error_rate_lift", "support"], ascending=[True, False, False]
    ).reset_index(drop=True)
