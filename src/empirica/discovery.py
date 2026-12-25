"""Failure-slice discovery with an honest split between search and confirmation.

*Search* scores every one- and two-condition threshold conjunction on one half of the labelled
deployment data. *Confirmation* re-tests only the few survivors on rows the search never saw, so
its p-values and effect estimates carry no search-induced selection bias. Confirmation uses
Fisher's exact test with Holm's step-down adjustment, which controls the family-wise error rate
under arbitrary dependence between overlapping slices.

Note what is being claimed: "error in this region is higher than elsewhere". That is true of any
region with inherently noisy labels. Whether it is a *fixable failure* is the investigation
engine's question, not this module's.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import fisher_exact

from empirica.types import Condition, FloatArray, Slice


@dataclass(frozen=True)
class DiscoveryConfig:
    n_thresholds: int = 17
    min_support: float = 0.05
    max_support: float = 0.40
    max_candidates: int = 3
    max_overlap: float = 0.5
    alpha: float = 0.05
    max_features: int = 60  # wider data is screened first; see _screen


@dataclass(frozen=True)
class SliceFinding:
    """A candidate slice with search-set and confirmation-set evidence kept apart."""

    where: Slice
    search_lift: float
    confirm_lift: float
    confirm_lift_low: float
    confirm_error: float
    confirm_n: int
    p_value: float
    p_adjusted: float
    confirmed: bool


def _llr(errors_in: FloatArray, n_in: FloatArray, total_err: float, total: float) -> FloatArray:
    """Signed binomial log-likelihood ratio of slice versus complement error rates."""
    n_out = total - n_in
    e_out = total_err - errors_in

    def loglik(e: FloatArray, n: FloatArray) -> FloatArray:
        p = np.clip(e / np.maximum(n, 1), 1e-12, 1 - 1e-12)
        return np.asarray(e * np.log(p) + (n - e) * np.log1p(-p))

    pooled = np.clip(total_err / total, 1e-12, 1 - 1e-12)
    null = total_err * np.log(pooled) + (total - total_err) * np.log1p(-pooled)
    stat = loglik(errors_in, n_in) + loglik(e_out, n_out) - null
    lift = errors_in / np.maximum(n_in, 1) - e_out / np.maximum(n_out, 1)
    return np.asarray(np.where(lift > 0, stat, -stat))


def _screen(x: FloatArray, err: FloatArray, config: DiscoveryConfig) -> list[int]:
    """All features, or on wide data the ``max_features`` with the strongest single conditions.

    Pairs are scored jointly, so memory grows with the square of the number of features. A pair
    of features that each show nothing alone can be missed beyond this limit.
    """
    if x.shape[1] <= config.max_features:
        return list(range(x.shape[1]))
    best = np.empty(x.shape[1])
    for j in range(x.shape[1]):
        cuts = np.unique(np.quantile(x[:, j], np.linspace(0.1, 0.9, config.n_thresholds)))
        above = x[:, j][:, None] > cuts[None, :]
        inside = np.concatenate([above, ~above], axis=1)
        n = inside.sum(axis=0).astype(np.float64)
        score = _llr(err @ inside, n, float(err.sum()), float(len(x)))
        usable = (n / len(x) >= config.min_support) & (n / len(x) <= config.max_support)
        best[j] = np.where(usable, score, -np.inf).max()
    return sorted(np.argsort(best)[::-1][:config.max_features].tolist())


def search_slices(x: FloatArray, err: FloatArray,
                  config: DiscoveryConfig | None = None) -> list[tuple[Slice, float]]:
    """Return up to ``max_candidates`` mutually non-redundant slices, best first."""
    config = config or DiscoveryConfig()
    if len(x) != len(err):
        raise ValueError("x and err must have the same number of rows")
    if len(x) == 0:
        raise ValueError("cannot search an empty dataset")
    conditions: list[Condition] = []
    for j in _screen(x, err, config):
        for t in np.unique(np.quantile(x[:, j], np.linspace(0.1, 0.9, config.n_thresholds))):
            conditions += [Condition(j, ">", float(t)), Condition(j, "<=", float(t))]
    m = np.column_stack([c.mask(x) for c in conditions]).astype(np.float64)
    n_pair = m.T @ m
    e_pair = m.T @ (m * err[:, None])
    feature = np.array([c.feature for c in conditions])
    # Diagonal entries are the single-condition slices; same-feature pairs are intervals.
    allowed = np.triu(np.ones_like(n_pair, dtype=bool), 1) & (feature[:, None] != feature[None, :])
    np.fill_diagonal(allowed, True)
    support = n_pair / len(x)
    allowed &= (support >= config.min_support) & (support <= config.max_support)
    score = np.where(allowed, _llr(e_pair, n_pair, float(err.sum()), float(len(x))), -np.inf)

    found: list[tuple[Slice, float]] = []
    chosen: list[np.ndarray] = []
    for flat in np.argsort(score, axis=None)[::-1][:5000]:
        i, k = np.unravel_index(flat, score.shape)
        if score[i, k] <= 0:
            break
        mask = (m[:, i] * m[:, k]) > 0
        if any((mask & c).sum() / (mask | c).sum() > config.max_overlap for c in chosen):
            continue
        members = (conditions[i],) if i == k else (conditions[i], conditions[k])
        found.append((Slice(members), float(err[mask].mean() - err[~mask].mean())))
        chosen.append(mask)
        if len(found) == config.max_candidates:
            break
    return found


def holm(p: FloatArray) -> FloatArray:
    """Holm step-down adjusted p-values."""
    order = np.argsort(p)
    scaled = (len(p) - np.arange(len(p))) * p[order]
    out = np.empty_like(p, dtype=float)
    out[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return out


def discover(x_search: FloatArray, err_search: FloatArray, x_confirm: FloatArray,
             err_confirm: FloatArray, config: DiscoveryConfig | None = None) -> list[SliceFinding]:
    """Search on one sample, confirm on another. Unconfirmed candidates are returned too.

    Findings are ordered by confirmation status, then by the lower 95% confidence bound on
    excess error, so a severe, well-supported slice outranks a larger but milder one.
    """
    config = config or DiscoveryConfig()
    candidates = search_slices(x_search, err_search, config)
    if not candidates:
        return []
    raw: list[tuple[Slice, float, float, float, float, int, float]] = []
    for where, lift in candidates:
        mask = where.mask(x_confirm)
        a, n_in = int(err_confirm[mask].sum()), int(mask.sum())
        b, n_out = int(err_confirm[~mask].sum()), int((~mask).sum())
        if n_in == 0 or n_out == 0:
            raw.append((where, lift, 0.0, -1.0, 0.0, n_in, 1.0))
            continue
        p = float(fisher_exact([[a, n_in - a], [b, n_out - b]], alternative="greater").pvalue)
        r_in, r_out = a / n_in, b / n_out
        se = np.sqrt(r_in * (1 - r_in) / n_in + r_out * (1 - r_out) / n_out)
        raw.append((where, lift, r_in - r_out, float(r_in - r_out - 1.96 * se), r_in, n_in, p))
    adjusted = holm(np.array([r[-1] for r in raw]))
    findings = [
        SliceFinding(where, lift, clift, low, cerr, n, p, float(q), bool(q <= config.alpha))
        for (where, lift, clift, low, cerr, n, p), q in zip(raw, adjusted, strict=True)
    ]
    return sorted(findings, key=lambda f: (not f.confirmed, -f.confirm_lift_low))
