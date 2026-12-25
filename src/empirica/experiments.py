"""Experiment definitions and their execution against any :class:`~empirica.types.Site`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property

import numpy as np
from scipy.stats import beta

from empirica.learner import Learner, errors, fit, proba
from empirica.types import FloatArray, IntArray, Site, Slice


class EmptySliceError(ValueError):
    """Too few deployment rows fall in the slice to measure anything."""


class MeasurementRequired(Exception):
    """Raised by a site when an experiment must wait for someone to supply measurements."""

    def __init__(self, experiment: str, rows: tuple[int, ...], count: int) -> None:
        super().__init__(f"{experiment} needs {count} measurements")
        self.experiment, self.rows, self.count = experiment, rows, count


class MeasurementRejected(Exception):
    """Raised by a site when supplied measurements cannot be used and must be supplied again."""

    def __init__(self, experiment: str, message: str) -> None:
        super().__init__(message)
        self.experiment = experiment


class Kind(StrEnum):
    ERROR_REDUCTION = "error_reduction"
    RATE = "rate"


@dataclass(frozen=True)
class Outcome:
    """Result of one experiment on one site."""

    value: float
    ci_low: float
    ci_high: float
    n: int
    model_fits: int
    detail: dict[str, float]


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    intervention: str
    control: str
    cost: float
    kind: Kind
    run: Callable[[Workbench], Outcome]


OBSERVATIONS = ("obs_deploy_error", "obs_log_mass_ratio", "obs_association_drift")


def _association(x: FloatArray, y: IntArray) -> FloatArray:
    if len(y) < 4 or y.min() == y.max():
        return np.zeros(x.shape[1])
    spread = x.std(axis=0) + 1e-9
    return np.asarray((x[y == 1].mean(axis=0) - x[y == 0].mean(axis=0)) / spread)


class Workbench:
    """Binds a site, a slice and a learner, and caches the shared control condition."""

    AUDIT_ROWS = 60
    ACQUIRE_ROWS = 300
    TOLERANCE = 0.5

    def __init__(self, site: Site, where: Slice, learner: Learner, seed: int) -> None:
        self.site, self.where, self.learner, self.seed = site, where, learner, seed
        self.data = site.data
        self.train_in = where.mask(self.data.x_train)
        self.deploy_in = where.mask(self.data.x_deploy)
        if self.deploy_in.sum() < 20:
            raise EmptySliceError("slice has fewer than 20 deployment rows; too few to investigate")

    def rng(self, purpose: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, purpose])

    @cached_property
    def slice_x(self) -> FloatArray:
        return self.data.x_deploy[self.deploy_in]

    @cached_property
    def slice_y(self) -> IntArray:
        return self.data.y_deploy[self.deploy_in]

    @cached_property
    def control_errors(self) -> FloatArray:
        model = fit(self.learner, self.data.x_train, self.data.y_train)
        return errors(model, self.slice_x, self.slice_y)

    @cached_property
    def oof(self) -> FloatArray:
        """Two-fold out-of-fold training probabilities."""
        fold = self.rng(1).integers(0, 2, len(self.data.y_train))
        out = np.empty(len(fold))
        for k in (0, 1):
            model = fit(self.learner, self.data.x_train[fold != k], self.data.y_train[fold != k])
            out[fold == k] = proba(model, self.data.x_train[fold == k])
        return out

    @cached_property
    def drift(self) -> FloatArray:
        """Per-feature change, train to deployment, in label association inside the slice."""
        return np.abs(
            _association(self.data.x_train[self.train_in], self.data.y_train[self.train_in])
            - _association(self.slice_x, self.slice_y))

    @cached_property
    def suspect_feature(self) -> int:
        return int(np.argmax(self.drift))

    def observe(self) -> dict[str, float]:
        """Free passive summaries of the failure. They describe it; they do not test it."""
        ratio = np.log((self.train_in.mean() + 1e-3) / (self.deploy_in.mean() + 1e-3))
        return dict(zip(OBSERVATIONS, (
            float(self.control_errors.mean()), float(ratio), float(self.drift.max())),
            strict=True))

    def reduction(self, new_errors: FloatArray, fits: int, **detail: float) -> Outcome:
        """Paired slice-error reduction with a normal-approximation 95% interval."""
        diff = self.control_errors - new_errors
        half = 1.96 * float(diff.std(ddof=1)) / np.sqrt(len(diff))
        mean = float(diff.mean())
        return Outcome(mean, mean - half, mean + half, len(diff), fits, detail)

    def refit(self, x: FloatArray, y: IntArray, learner: Learner | None = None) -> Outcome:
        return self.reduction(errors(fit(learner or self.learner, x, y),
                                     self.slice_x, self.slice_y), 1)


def _rate(k: int, n: int, **detail: float) -> Outcome:
    """Exact Clopper-Pearson interval for a proportion."""
    low = float(beta.ppf(0.025, k, n - k + 1)) if k > 0 else 0.0
    high = float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    return Outcome(k / n, low, high, n, 0, detail)


def _train_holdout(b: Workbench) -> Outcome:
    """Swap the environment, keep the learner: does held-out *training* data fail too?"""
    wrong = ((b.oof > 0.5).astype(int) != b.data.y_train)[b.train_in]
    # Two pseudo-errors in four pseudo-rows keep tiny slices away from 0 and 1.
    out = _rate(int(wrong.sum()) + 2, len(wrong) + 4)
    return Outcome(out.value, out.ci_low, out.ci_high, len(wrong), 2, {})


def _bootstrap_refit(b: Workbench) -> Outcome:
    rows = b.rng(2).integers(0, len(b.data.y_train), len(b.data.y_train))
    return b.refit(b.data.x_train[rows], b.data.y_train[rows])


def _ablate_feature(b: Workbench) -> Outcome:
    keep = np.arange(b.data.x_train.shape[1]) != b.suspect_feature
    model = fit(b.learner, b.data.x_train[:, keep], b.data.y_train)
    return b.reduction(errors(model, b.slice_x[:, keep], b.slice_y), 1,
                       feature=float(b.suspect_feature))


def _raise_capacity(b: Workbench) -> Outcome:
    return b.refit(b.data.x_train, b.data.y_train, b.learner.high_capacity())


def _prune_suspect(b: Workbench) -> Outcome:
    assigned = np.where(b.data.y_train == 1, b.oof, 1 - b.oof)
    keep = ~(b.train_in & (assigned < 0.4))
    return b.refit(b.data.x_train[keep], b.data.y_train[keep])


def _refit_deploy(b: Workbench) -> Outcome:
    """Cross-fitted: slice rows are predicted by a model that never saw them."""
    fold = b.rng(3).integers(0, 2, len(b.slice_y))
    out = np.empty(len(fold))
    x_rest, y_rest = b.data.x_train[~b.train_in], b.data.y_train[~b.train_in]
    for k in (0, 1):
        model = fit(b.learner, np.vstack([x_rest, b.slice_x[fold != k]]),
                    np.concatenate([y_rest, b.slice_y[fold != k]]))
        out[fold == k] = errors(model, b.slice_x[fold == k], b.slice_y[fold == k])
    return b.reduction(out, 2)


def _acquire_train(b: Workbench) -> Outcome:
    x_new, y_new = b.site.acquire_training(b.where, b.ACQUIRE_ROWS)
    return b.refit(np.vstack([b.data.x_train, x_new]), np.concatenate([b.data.y_train, y_new]))


def _audit_labels(b: Workbench) -> Outcome:
    pool = np.flatnonzero(b.train_in)
    if len(pool) == 0:
        return Outcome(0.0, 0.0, 1.0, 0, 0, {})
    rows = b.rng(4).choice(pool, min(b.AUDIT_ROWS, len(pool)), replace=False)
    wrong = int((b.site.audit_training_labels(rows) != b.data.y_train[rows]).sum())
    return _rate(wrong, len(rows))


def _remeasure(b: Workbench) -> Outcome:
    pool = np.flatnonzero(b.deploy_in)
    rows = b.rng(5).choice(pool, min(b.AUDIT_ROWS, len(pool)), replace=False)
    scale = b.data.x_train.std(axis=0) + 1e-9
    moved = np.abs(b.site.remeasure_deployment(rows) - b.data.x_deploy[rows]) / scale > b.TOLERANCE
    counts = moved.sum(axis=0)
    return _rate(int(counts.max()), len(rows), feature=float(counts.argmax()))


_FIT, _BUY = "current model on the same slice rows", "recorded values of the same rows"

# Costs are in arbitrary units: about one model fit = 1; anything needing people costs more.
EXPERIMENTS: dict[str, ExperimentSpec] = {
    s.name: s
    for s in (
        ExperimentSpec("bootstrap_refit", "refit on a bootstrap resample (placebo)", _FIT, 1.0,
                       Kind.ERROR_REDUCTION, _bootstrap_refit),
        ExperimentSpec("train_holdout", "score slice rows held out from the training data",
                       "current model on deployment slice rows", 1.0, Kind.RATE, _train_holdout),
        ExperimentSpec("ablate_feature", "remove the feature whose association drifted most",
                       _FIT, 1.0, Kind.ERROR_REDUCTION, _ablate_feature),
        ExperimentSpec("raise_capacity", "refit with a larger model", _FIT, 1.5,
                       Kind.ERROR_REDUCTION, _raise_capacity),
        ExperimentSpec("prune_suspect", "drop slice rows whose label the model disputes, refit",
                       _FIT, 1.5, Kind.ERROR_REDUCTION, _prune_suspect),
        ExperimentSpec("refit_deploy", "swap slice training rows for deployment rows (cross-fit)",
                       _FIT, 2.0, Kind.ERROR_REDUCTION, _refit_deploy),
        ExperimentSpec("audit_labels", "independently re-annotate training rows in the slice",
                       _BUY, 6.0, Kind.RATE, _audit_labels),
        ExperimentSpec("remeasure", "re-measure deployment features in the slice",
                       _BUY, 6.0, Kind.RATE, _remeasure),
        ExperimentSpec("acquire_train", "collect new slice rows via the training process",
                       _FIT, 8.0, Kind.ERROR_REDUCTION, _acquire_train),
    )
}


def to_scale(name: str, value: float) -> float:
    """Map a raw outcome to the scale on which its distribution is modelled."""
    if name in EXPERIMENTS and EXPERIMENTS[name].kind is Kind.RATE:
        return float(np.arcsin(np.sqrt(np.clip(value, 0.0, 1.0))))
    return float(value)
