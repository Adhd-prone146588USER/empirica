"""Univariate forecasting: rolling-origin backtests and discovery of periods that fail.

Scope is stated honestly: this module finds *when* a forecaster fails and compares models. The
causal engine is not applied to time series, because its twins assume exchangeable rows.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from empirica.types import FloatArray


@dataclass(frozen=True)
class ForecastConfig:
    family: str = "ridge_lags"
    horizon: int = 7
    season: int = 7
    folds: int = 6
    min_train: int = 60

    def __post_init__(self) -> None:
        if self.family not in FORECASTERS:
            raise ValueError(f"unknown forecaster {self.family!r}; choose from "
                             f"{sorted(FORECASTERS)}")
        if not (1 <= self.horizon <= 365 and 1 <= self.season <= 366 and 2 <= self.folds <= 50):
            raise ValueError("horizon, season or folds is out of range")


def _seasonal_naive(y: FloatArray, cfg: ForecastConfig) -> FloatArray:
    last = y[-cfg.season:]
    return np.resize(last, cfg.horizon)


def _lag_matrix(y: FloatArray, lags: np.ndarray, season: int) -> tuple[FloatArray, FloatArray]:
    start = int(lags.max())
    rows = np.arange(start, len(y))
    phase = 2 * np.pi * rows / season
    return np.column_stack([y[rows[:, None] - lags[None, :]], np.sin(phase), np.cos(phase)]), y[
        rows]


def _recursive(model_of: Callable[[], Any]) -> Callable[[FloatArray, ForecastConfig], FloatArray]:
    def forecast(y: FloatArray, cfg: ForecastConfig) -> FloatArray:
        lags = np.unique([1, 2, 3, cfg.season, cfg.season + 1, 2 * cfg.season])
        lags = lags[lags < len(y) // 3]
        level, scale = float(y.mean()), float(y.std()) + 1e-9
        z = (y - level) / scale
        x, target = _lag_matrix(z, lags, cfg.season)
        model = model_of().fit(x, target)
        history = list(z)
        for _ in range(cfg.horizon):
            t = len(history)
            phase = 2 * np.pi * t / cfg.season
            row = [history[t - k] for k in lags] + [np.sin(phase), np.cos(phase)]
            history.append(float(model.predict(np.array([row]))[0]))
        return np.asarray(np.array(history[-cfg.horizon:]) * scale + level, dtype=np.float64)
    return forecast


FORECASTERS: dict[str, Callable[[FloatArray, ForecastConfig], FloatArray]] = {
    "seasonal_naive": _seasonal_naive,
    "ridge_lags": _recursive(lambda: Ridge(alpha=1.0)),
    "boosted_lags": _recursive(lambda: HistGradientBoostingRegressor(
        max_iter=60, max_leaf_nodes=8, early_stopping=False, random_state=0)),
}


def backtest(y: FloatArray, cfg: ForecastConfig) -> dict[str, Any]:
    """Rolling-origin evaluation. Every forecast uses only values before its origin."""
    if not np.isfinite(y).all():
        raise ValueError("the series has missing or infinite values")
    needed = max(cfg.min_train, 3 * cfg.season) + 2 * cfg.horizon
    if len(y) < needed:
        raise ValueError(f"the series has {len(y)} points; at least {needed} are needed")
    folds = min(cfg.folds, (len(y) - max(cfg.min_train, 3 * cfg.season)) // cfg.horizon)
    index, predicted, step = [], [], []
    for k in range(folds, 0, -1):
        origin = len(y) - k * cfg.horizon
        predicted.append(FORECASTERS[cfg.family](y[:origin], cfg))
        index.append(np.arange(origin, origin + cfg.horizon))
        step.append(np.arange(1, cfg.horizon + 1))
    i, p, h = np.concatenate(index), np.concatenate(predicted), np.concatenate(step)
    naive_scale = float(np.abs(y[cfg.season:] - y[:-cfg.season]).mean()) + 1e-12
    error = np.abs(y[i] - p)
    return {"index": i.tolist(), "actual": y[i].tolist(), "predicted": p.tolist(),
            "horizon": h.tolist(), "mae": float(error.mean()),
            "rmse": float(np.sqrt(np.mean((y[i] - p) ** 2))),
            "mase": float(error.mean() / naive_scale), "folds": folds,
            "mae_by_horizon": [float(error[h == s].mean()) for s in range(1, cfg.horizon + 1)],
            "failing_periods": failing_periods(error)}


def failing_periods(error: FloatArray, *, min_length: int = 5, max_share: float = 0.5,
                    permutations: int = 500, block: int = 5, alpha: float = 0.05,
                    seed: int = 0) -> list[dict[str, Any]]:
    """Contiguous periods with significantly elevated error, by a scan statistic.

    The largest standardised window mean is compared with its distribution under a circular block
    bootstrap of the errors, which keeps short-range autocorrelation. Because the *maximum* over
    all windows is calibrated, the chance of reporting any period in a homogeneous series is about
    ``alpha``. Remaining periods are found by masking and repeating.
    """
    error = np.asarray(error, dtype=float)
    rng = np.random.default_rng(seed)
    found: list[dict[str, Any]] = []
    usable = np.ones(len(error), dtype=bool)
    for _ in range(3):
        rest = error[usable]
        if len(rest) < 4 * min_length:
            break
        score, start, stop = _best_window(np.where(usable, error, rest.mean()), min_length,
                                          int(len(error) * max_share))
        null = np.empty(permutations)
        blocks = int(np.ceil(len(error) / block))
        for b in range(permutations):
            begin = rng.integers(0, len(rest), blocks)
            draw = rest[(begin[:, None] + np.arange(block)) % len(rest)].ravel()[:len(error)]
            null[b] = _best_window(draw, min_length, int(len(error) * max_share))[0]
        p = float((1 + (null >= score).sum()) / (1 + permutations))
        if p > alpha:
            break
        found.append({"start": int(start), "stop": int(stop), "p_value": p,
                      "error": float(error[start:stop].mean()),
                      "error_elsewhere": float(np.delete(error, np.s_[start:stop]).mean())})
        usable[start:stop] = False
    return found


def _best_window(e: FloatArray, shortest: int, longest: int) -> tuple[float, int, int]:
    z = (e - e.mean()) / (e.std() + 1e-12)
    total = np.concatenate([[0.0], np.cumsum(z)])
    best = (-np.inf, 0, shortest)
    for length in range(shortest, max(longest, shortest) + 1):
        sums = (total[length:] - total[:-length]) / np.sqrt(length)
        k = int(np.argmax(sums))
        if sums[k] > best[0]:
            best = (float(sums[k]), k, k + length)
    return best
