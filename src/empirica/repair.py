"""Repair candidates, ranking and an independent verifier.

Repairs are filtered by the diagnosis, ranked by a cross-fitted estimate on investigation data, and
judged on a verification split no earlier stage has touched. If several repairs are judged on the
same split, pass their number as ``tested`` so the error rate is shared between them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cached_property

import numpy as np
from scipy.stats import norm

from empirica.hypotheses import Mechanism, parts_of
from empirica.learner import Learner, Model, fit, proba
from empirica.planner import Conclusion, Verdict
from empirica.types import BoolArray, FloatArray, IntArray, SiteData, Slice


@dataclass(frozen=True)
class Predictor:
    model: Model
    columns: tuple[int, ...]

    def proba(self, x: FloatArray) -> FloatArray:
        return proba(self.model, x[:, list(self.columns)])


@dataclass(frozen=True)
class RepairContext:
    """What a repair may use. ``acquired`` holds newly collected slice rows, if any were bought."""

    data: SiteData
    where: Slice
    learner: Learner
    suspect_feature: int
    acquired: tuple[FloatArray, IntArray] | None = None

    @property
    def columns(self) -> tuple[int, ...]:
        return tuple(range(self.data.x_train.shape[1]))

    @cached_property
    def in_train(self) -> BoolArray:
        return self.where.mask(self.data.x_train)

    @cached_property
    def in_deploy(self) -> BoolArray:
        return self.where.mask(self.data.x_deploy)


def baseline(ctx: RepairContext) -> Predictor:
    return Predictor(fit(ctx.learner, ctx.data.x_train, ctx.data.y_train), ctx.columns)


def _use_deployment_slice(ctx: RepairContext) -> Predictor:
    d, keep, take = ctx.data, ~ctx.in_train, ctx.in_deploy
    return Predictor(fit(ctx.learner, np.vstack([d.x_train[keep], d.x_deploy[take]]),
                         np.concatenate([d.y_train[keep], d.y_deploy[take]])), ctx.columns)


def _collect_slice_rows(ctx: RepairContext) -> Predictor:
    """Add slice rows: those from deployment, plus newly acquired training rows if available."""
    d, take = ctx.data, ctx.in_deploy
    x, y = [d.x_train, d.x_deploy[take]], [d.y_train, d.y_deploy[take]]
    if ctx.acquired is not None:
        x.append(ctx.acquired[0])
        y.append(ctx.acquired[1])
    return Predictor(fit(ctx.learner, np.vstack(x), np.concatenate(y)), ctx.columns)


def _drop_suspect_feature(ctx: RepairContext) -> Predictor:
    columns = tuple(c for c in ctx.columns if c != ctx.suspect_feature)
    d = ctx.data
    return Predictor(fit(ctx.learner, d.x_train[:, list(columns)], d.y_train), columns)


def _raise_capacity(ctx: RepairContext) -> Predictor:
    d = ctx.data
    return Predictor(fit(ctx.learner.high_capacity(), d.x_train, d.y_train), ctx.columns)


def _out_of_fold(learner: Learner, x: FloatArray, y: IntArray, folds: int) -> FloatArray:
    fold = np.random.default_rng(0).integers(0, folds, len(y))
    out = np.full(len(y), 0.5)
    for k in range(folds):
        if (fold == k).any() and (fold != k).any():
            out[fold == k] = proba(fit(learner, x[fold != k], y[fold != k]), x[fold == k])
    return out


def _prune_suspect_labels(ctx: RepairContext) -> Predictor:
    """Drop slice rows whose recorded label an out-of-fold model finds implausible."""
    d = ctx.data
    p = _out_of_fold(ctx.learner, d.x_train, d.y_train, 3)
    keep = ~(ctx.in_train & (np.where(d.y_train == 1, p, 1 - p) < 0.4))
    return Predictor(fit(ctx.learner, d.x_train[keep], d.y_train[keep]), ctx.columns)


def _upweight_slice(ctx: RepairContext) -> Predictor:
    """Triple the weight of slice rows. Done by repetition, so it works for every learner."""
    d, extra = ctx.data, np.repeat(np.flatnonzero(ctx.in_train), 2)
    return Predictor(fit(ctx.learner, np.vstack([d.x_train, d.x_train[extra]]),
                         np.concatenate([d.y_train, d.y_train[extra]])), ctx.columns)


def _tune_hyperparameters(ctx: RepairContext) -> Predictor:
    """Pick the recipe with the lowest cross-validated training log loss."""
    d = ctx.data

    def log_loss(learner: Learner) -> float:
        p = np.clip(_out_of_fold(learner, d.x_train, d.y_train, 3), 1e-6, 1 - 1e-6)
        return float(-np.mean(np.where(d.y_train == 1, np.log(p), np.log1p(-p))))

    best = min((ctx.learner, *ctx.learner.variants()), key=log_loss)
    return Predictor(fit(best, d.x_train, d.y_train), ctx.columns)


@dataclass(frozen=True)
class RepairSpec:
    name: str
    category: str
    description: str
    build: Callable[[RepairContext], Predictor]


REPAIRS: dict[str, RepairSpec] = {r.name: r for r in (
    RepairSpec("use_deployment_slice", "data",
               "Replace the slice's training rows with labelled deployment rows.",
               _use_deployment_slice),
    RepairSpec("collect_slice_rows", "data",
               "Add deployment rows, and any newly collected rows, to the slice's training data.",
               _collect_slice_rows),
    RepairSpec("prune_suspect_labels", "data",
               "Remove slice training rows whose labels look wrong.", _prune_suspect_labels),
    RepairSpec("upweight_slice", "training", "Give slice training rows three times the weight.",
               _upweight_slice),
    RepairSpec("drop_suspect_feature", "feature",
               "Remove the feature whose link to the label changed most.",
               _drop_suspect_feature),
    RepairSpec("raise_capacity", "model", "Use a larger model of the same family.",
               _raise_capacity),
    RepairSpec("tune_hyperparameters", "model",
               "Choose hyper-parameters by cross-validation on the training data.",
               _tune_hyperparameters),
)}

# Repairs that address each mechanism. Intrinsic difficulty has none. Neither does silent
# replacement: the information is gone, so the fix belongs upstream of the model.
REPAIRS_FOR: dict[Mechanism, tuple[str, ...]] = {
    Mechanism.INTRINSIC: (),
    Mechanism.LABEL: ("use_deployment_slice", "prune_suspect_labels"),
    Mechanism.CONCEPT: ("use_deployment_slice",),
    Mechanism.COVARIATE: ("collect_slice_rows", "use_deployment_slice", "upweight_slice"),
    Mechanism.MISSING: (),
    Mechanism.SHORTCUT: ("drop_suspect_feature", "use_deployment_slice"),
    Mechanism.UNDERFIT: ("raise_capacity", "tune_hyperparameters"),
    Mechanism.UNMODELLED: (),
}

UPSTREAM_ADVICE: dict[Mechanism, str] = {
    Mechanism.LABEL: "Correct the labelling process for this slice, or new data will repeat it.",
    Mechanism.COVARIATE: "Change data collection so this slice is sampled at its real frequency.",
    Mechanism.MISSING: ("Restore the feature at its source. No change to the model can recover "
                        "information that never arrives."),
    Mechanism.SHORTCUT: "Find out why the feature tracks the label in training data.",
    Mechanism.CONCEPT: "Plan regular retraining: the relation has changed and may change again.",
    Mechanism.UNDERFIT: "Reconsider the model family for data like this.",
    Mechanism.INTRINSIC: "Collect new, more informative features, or route these cases to people.",
}


def relevant_repairs(conclusion: Conclusion) -> tuple[str, ...]:
    """Repairs that address any cause still credible.

    The cause need not be settled: a repair is relevant if it addresses something the evidence has
    not ruled out. When no listed cause fits, the diagnosis gives no guidance and every repair is
    returned.
    """
    if conclusion.verdict is Verdict.NO_FIT:
        return tuple(REPAIRS)
    causes = {p for c in conclusion.credible_set for p in parts_of(c)}
    return tuple(n for n in REPAIRS if any(n in REPAIRS_FOR[m] for m in causes))


@dataclass(frozen=True)
class RepairEstimate:
    """Cross-fitted effect on investigation data. Used to rank, never to accept."""

    repair: str
    slice_gain: float
    slice_gain_low: float
    outside_change: float

    @property
    def score(self) -> float:
        return self.slice_gain_low - max(self.outside_change, 0.0)


def estimate_repairs(ctx: RepairContext, names: Sequence[str] = tuple(REPAIRS)
                     ) -> list[RepairEstimate]:
    """Rank repairs without touching verification data, best first.

    Two-fold cross-fitting over the deployment rows: a repair that trains on deployment rows is
    scored only on rows it did not see.
    """
    d = ctx.data
    fold = np.random.default_rng(1).integers(0, 2, len(d.y_deploy))
    before = baseline(ctx)
    base = _wrong(before.proba(d.x_deploy), d.y_deploy)
    out = []
    for name in names:
        diff = np.zeros(len(fold))
        for k in (0, 1):
            seen, held = fold != k, fold == k
            part = replace(ctx, data=SiteData(d.x_train, d.y_train, d.x_deploy[seen],
                                              d.y_deploy[seen]))
            after = REPAIRS[name].build(part)
            diff[held] = base[held] - _wrong(after.proba(d.x_deploy[held]), d.y_deploy[held])
        inside, outside = diff[ctx.in_deploy], diff[~ctx.in_deploy]
        half = float(inside.std(ddof=1) / np.sqrt(len(inside)))
        out.append(RepairEstimate(name, float(inside.mean()), float(inside.mean()) - half,
                                  float(-outside.mean()) if len(outside) else 0.0))
    return sorted(out, key=lambda e: (-e.score, e.repair))


def propose_repair(conclusion: Conclusion, estimates: Sequence[RepairEstimate]) -> str | None:
    """The best-ranked relevant repair with an estimated benefit, or none."""
    relevant = relevant_repairs(conclusion)
    return next((e.repair for e in estimates if e.repair in relevant and e.score > 0), None)


class Decision(StrEnum):
    ACCEPT = "accept"
    REJECT = "reject"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class VerifierConfig:
    alpha: float = 0.05
    harm_margin: float = 0.03
    calibration_margin: float = 0.02
    robustness_noise: float = 0.10
    seed: int = 0
    tested: int = 1  # repairs judged on this same verification split


@dataclass(frozen=True)
class GroupResult:
    group: str
    n: int
    error_before: float
    error_after: float
    change: float
    low: float
    high: float


@dataclass(frozen=True)
class RepairReport:
    repair: str
    decision: Decision
    reasons: tuple[str, ...]
    target: GroupResult
    groups: tuple[GroupResult, ...]
    worst_group_before: float
    worst_group_after: float
    ece_before: float
    ece_after: float
    noisy_error_before: float
    noisy_error_after: float


def expected_calibration_error(p: FloatArray, y: IntArray, bins: int = 10) -> float:
    which = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[which == b].mean() - y[which == b].mean()) * (which == b).mean()
                     for b in range(bins) if (which == b).any()))


def _wrong(p: FloatArray, y: IntArray) -> FloatArray:
    return np.asarray((p > 0.5).astype(np.int64) != y, dtype=np.float64)


MIN_GROUP = 30


def audit_groups(x: FloatArray, where: Slice) -> dict[str, np.ndarray]:
    """Groups fixed before results are seen: everything, non-slice rows, feature halves.

    When the median is also the maximum (a mostly-1 indicator), the split is below against at the
    maximum. Halves with fewer than ``MIN_GROUP`` rows cannot show or exclude harm, and are left
    out; their rows still count in ``overall``.
    """
    inside = where.mask(x)
    groups = {"overall": np.ones(len(x), dtype=bool), "outside_slice": ~inside}
    for j in range(x.shape[1]):
        cut = np.median(x[:, j])
        high = x[:, j] > cut
        if not high.any():
            high = x[:, j] >= cut
        for side, mask in (("low", ~high), ("high", high)):
            if mask.sum() >= MIN_GROUP:
                groups[f"x{j}_{side}"] = mask
    return groups


def verify_repair(name: str, before: Predictor, after: Predictor, x: FloatArray, y: IntArray,
                  where: Slice, config: VerifierConfig | None = None) -> RepairReport:
    """Judge one repair on untouched data.

    Accept needs both (i) a one-sided lower bound on target-slice improvement above zero and
    (ii) simultaneous (Bonferroni) upper bounds showing no audited group is harmed by more than
    ``harm_margin``, plus calibration and noise-robustness checks. Failure of (ii) with a group
    shown to be harmed rejects; anything merely unproven is inconclusive.
    """
    cfg = config or VerifierConfig()
    if cfg.tested < 1:
        raise ValueError("tested must be at least 1")
    level = cfg.alpha / cfg.tested
    p0, p1 = before.proba(x), after.proba(x)
    e0, e1 = _wrong(p0, y), _wrong(p1, y)

    def compare(label: str, mask: np.ndarray, alpha: float) -> GroupResult:
        diff = (e1 - e0)[mask]
        n = len(diff)
        se = float(diff.std(ddof=1)) / np.sqrt(n) if n > 1 else np.inf
        z = float(norm.ppf(1 - alpha))
        return GroupResult(label, n, float(e0[mask].mean()), float(e1[mask].mean()),
                           float(diff.mean()), float(diff.mean() - z * se),
                           float(diff.mean() + z * se))

    inside = where.mask(x)
    if inside.sum() < 30:
        raise ValueError("fewer than 30 verification rows fall in the slice")
    target = compare("target_slice", inside, level)
    masks = audit_groups(x, where)
    groups = tuple(compare(g, m, level / len(masks)) for g, m in masks.items())
    noise = np.random.default_rng(cfg.seed).normal(0, cfg.robustness_noise, x.shape) * x.std(0)
    n0, n1 = (float(_wrong(m.proba(x + noise), y).mean()) for m in (before, after))
    c0, c1 = expected_calibration_error(p0, y), expected_calibration_error(p1, y)

    reasons: list[str] = []
    harmed = [g.group for g in groups if g.low > 0]
    unproven = [g.group for g in groups if g.high > cfg.harm_margin]
    if harmed:
        reasons.append("error rose in: " + ", ".join(harmed))
    if target.low > 0:
        reasons.append("target slice got worse")
    if c1 > c0 + cfg.calibration_margin:
        reasons.append(f"calibration error rose from {c0:.3f} to {c1:.3f}")
    if n1 > n0 + cfg.harm_margin:
        reasons.append("less robust to input noise")
    if reasons:
        decision = Decision.REJECT
    elif target.high >= 0:
        decision = Decision.INCONCLUSIVE
        reasons.append("no demonstrated improvement in the target slice")
    elif unproven:
        decision = Decision.INCONCLUSIVE
        reasons.append("harm beyond margin not excluded in: " + ", ".join(unproven))
    else:
        decision = Decision.ACCEPT
        reasons.append("target slice improved; no audited group harmed beyond the margin")
    everything = (target, *groups)
    return RepairReport(name, decision, tuple(reasons), target, groups,
                        max(g.error_before for g in everything),
                        max(g.error_after for g in everything), c0, c1, n0, n1)
