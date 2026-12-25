"""Compare a new batch of data with a reference: drift, data quality and performance."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import ks_2samp, norm

from empirica.types import FloatArray, IntArray, Slice


@dataclass(frozen=True)
class MonitorConfig:
    psi_threshold: float = 0.20
    false_discovery_rate: float = 0.01
    error_increase: float = 0.03
    alpha: float = 0.01
    missing_increase: float = 0.05


def psi(reference: FloatArray, batch: FloatArray, bins: int = 10) -> float:
    """Population stability index over reference quantile bins."""
    cuts = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    size = len(cuts) + 1
    a = np.bincount(np.searchsorted(cuts, reference, side="right"), minlength=size) + 0.5
    b = np.bincount(np.searchsorted(cuts, batch, side="right"), minlength=size) + 0.5
    p, q = a / a.sum(), b / b.sum()
    return float(((q - p) * np.log(q / p)).sum())


def benjamini_hochberg(p: FloatArray) -> FloatArray:
    order = np.argsort(p)
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    out = np.empty(len(p))
    out[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    return out


def _worse(errors_new: int, n_new: int, errors_old: int, n_old: int) -> tuple[float, float]:
    """Error increase and the one-sided two-proportion p-value."""
    a, b = errors_new / n_new, errors_old / n_old
    pooled = (errors_new + errors_old) / (n_new + n_old)
    se = np.sqrt(max(pooled * (1 - pooled), 1e-12) * (1 / n_new + 1 / n_old))
    return a - b, float(norm.sf((a - b) / se))


def compare_batch(x_ref: FloatArray, x_new: FloatArray, names: Sequence[str],
                  config: MonitorConfig | None = None, *,
                  missing_ref: Mapping[str, float] | None = None,
                  missing_new: Mapping[str, float] | None = None,
                  wrong_ref: FloatArray | None = None, wrong_new: FloatArray | None = None,
                  slices: Mapping[str, Slice] | None = None) -> dict[str, Any]:
    """Drift per feature, performance change overall and in watched slices, and alerts.

    A drift alert needs both a material shift (PSI) and statistical evidence (Kolmogorov-Smirnov
    with false-discovery control), because in large batches trivial shifts are significant.
    """
    cfg = config or MonitorConfig()
    if len(x_new) < 30:
        raise ValueError("a batch needs at least 30 rows")
    raw = np.array([ks_2samp(x_ref[:, j], x_new[:, j]).pvalue for j in range(len(names))])
    q = benjamini_hochberg(raw)
    drift: list[dict[str, Any]] = [
        {"feature": n, "psi": psi(x_ref[:, j], x_new[:, j]), "q_value": float(q[j]),
         "reference_mean": float(x_ref[:, j].mean()), "batch_mean": float(x_new[:, j].mean())}
        for j, n in enumerate(names)]
    alerts: list[dict[str, Any]] = []
    for d in drift:
        d["drifted"] = bool(d["psi"] > cfg.psi_threshold
                            and d["q_value"] < cfg.false_discovery_rate)
        if d["drifted"]:
            alerts.append({"kind": "drift", "severity": "warning", "subject": d["feature"],
                           "message": f"{d['feature']} has drifted (PSI {d['psi']:.2f})"})
    for name, rate in (missing_new or {}).items():
        before = (missing_ref or {}).get(name, 0.0)
        if rate - before > cfg.missing_increase:
            alerts.append({"kind": "missingness", "severity": "warning", "subject": name,
                           "message": f"{name}: missing values rose from {before:.0%} "
                                      f"to {rate:.0%}"})
    performance: list[dict[str, Any]] = []
    if wrong_ref is not None and wrong_new is not None:
        watched: dict[str, Slice | None] = {"overall": None, **(slices or {})}
        for label, where in watched.items():
            a = wrong_ref if where is None else wrong_ref[where.mask(x_ref)]
            b = wrong_new if where is None else wrong_new[where.mask(x_new)]
            if len(a) < 20 or len(b) < 20:
                continue
            change, p = _worse(int(b.sum()), len(b), int(a.sum()), len(a))
            worse = change > cfg.error_increase and p < cfg.alpha / len(watched)
            performance.append({"group": label, "n": len(b), "error": float(b.mean()),
                                "reference_error": float(a.mean()), "change": change,
                                "p_value": p, "degraded": bool(worse)})
            if worse:
                alerts.append({"kind": "performance", "severity": "critical", "subject": label,
                               "message": f"Error in {label} rose from {a.mean():.1%} "
                                          f"to {b.mean():.1%}"})
    return {"n": len(x_new), "drift": sorted(drift, key=lambda d: -float(d["psi"])),
            "performance": performance, "alerts": alerts}


def wrong_predictions(p: FloatArray, y: IntArray) -> FloatArray:
    return np.asarray((p > 0.5).astype(np.int64) != y, dtype=np.float64)
