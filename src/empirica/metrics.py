"""Model-quality reports from probabilities and labels."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from empirica.repair import expected_calibration_error
from empirica.types import FloatArray, IntArray


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(max(centre - half, 0.0)), float(min(centre + half, 1.0))


def classification_report(p: FloatArray, y: IntArray, x: FloatArray | None = None,
                          names: Sequence[str] = ()) -> dict[str, Any]:
    """Headline metrics, calibration, score distributions and error by feature group."""
    if len(p) != len(y) or len(y) == 0:
        raise ValueError("probabilities and labels must be non-empty and equally long")
    q = np.clip(p, 1e-6, 1 - 1e-6)
    hat = (p > 0.5).astype(np.int64)
    wrong = (hat != y).astype(float)
    both = 0 < y.sum() < len(y)
    tp, tn = int(((hat == 1) & (y == 1)).sum()), int(((hat == 0) & (y == 0)).sum())
    fp, fn = int(((hat == 1) & (y == 0)).sum()), int(((hat == 0) & (y == 1)).sum())
    low, high = wilson(float(wrong.sum()), len(y))
    edges = np.linspace(0, 1, 11)
    which = np.minimum((p * 10).astype(int), 9)
    reliability = []
    for b in range(10):
        m = which == b
        if m.any():
            lo, hi = wilson(float(y[m].sum()), int(m.sum()))
            reliability.append({"bin_low": float(edges[b]), "bin_high": float(edges[b + 1]),
                                "n": int(m.sum()), "predicted": float(p[m].mean()),
                                "observed": float(y[m].mean()), "low": lo, "high": hi})
    bins = np.linspace(0, 1, 21)
    report: dict[str, Any] = {
        "n": len(y), "positive_rate": float(y.mean()), "error_rate": float(wrong.mean()),
        "error_rate_ci": [low, high], "accuracy": 1 - float(wrong.mean()),
        "auc": float(roc_auc_score(y, p)) if both else None,
        "log_loss": float(-np.mean(np.where(y == 1, np.log(q), np.log1p(-q)))),
        "brier": float(np.mean((p - y) ** 2)),
        "calibration_error": expected_calibration_error(p, y),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn}, "reliability": reliability,
        "score_histogram": {"edges": bins.tolist(),
                            "negative": np.histogram(p[y == 0], bins)[0].tolist(),
                            "positive": np.histogram(p[y == 1], bins)[0].tolist()}}
    if both:
        fpr, tpr, _ = roc_curve(y, p)
        keep = np.unique(np.linspace(0, len(fpr) - 1, 60).astype(int))
        report["roc"] = {"fpr": fpr[keep].tolist(), "tpr": tpr[keep].tolist()}
    if x is not None:
        report["error_by_feature"] = error_by_feature(x, wrong, names)
    return report


def error_by_feature(x: FloatArray, wrong: FloatArray, names: Sequence[str],
                     keep: int = 12) -> list[dict[str, Any]]:
    """Error rate across each feature's range, most uneven features first."""
    out: list[dict[str, Any]] = []
    overall = float(wrong.mean())
    for j, name in enumerate(names):
        cuts = np.unique(np.quantile(x[:, j], np.linspace(0, 1, 9)))
        if len(cuts) < 2:
            continue
        which = np.clip(np.searchsorted(cuts, x[:, j], side="right") - 1, 0, len(cuts) - 2) \
            if len(cuts) > 2 else (x[:, j] > cuts[0]).astype(int)
        groups = []
        for b in np.unique(which):
            m = which == b
            lo, hi = wilson(float(wrong[m].sum()), int(m.sum()))
            groups.append({"from": float(x[m, j].min()), "to": float(x[m, j].max()),
                           "n": int(m.sum()), "error": float(wrong[m].mean()), "low": lo,
                           "high": hi})
        spread = sum(g["n"] * (g["error"] - overall) ** 2 for g in groups) / len(wrong)
        out.append({"feature": name, "groups": groups, "unevenness": float(np.sqrt(spread))})
    return sorted(out, key=lambda f: -f["unevenness"])[:keep]
