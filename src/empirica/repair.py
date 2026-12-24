"""Repair candidates and an independent verifier.

Repairs are chosen from the diagnosis, fitted on investigation data, and judged on a verification
split no earlier stage has touched. The verifier tests one pre-chosen repair, so there is no
selection effect to correct for beyond the simultaneous group comparisons.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.stats import norm

from empirica.hypotheses import Mechanism
from empirica.learner import LearnerConfig, Model, fit, proba
from empirica.planner import Conclusion, Verdict
from empirica.types import FloatArray, IntArray, Site, Slice


@dataclass(frozen=True)
class Predictor:
    model: Model
    columns: tuple[int, ...]

    def proba(self, x: FloatArray) -> FloatArray:
        return proba(self.model, x[:, list(self.columns)])


@dataclass(frozen=True)
class RepairContext:
    site: Site
    where: Slice
    learner: LearnerConfig
    suspect_feature: int


def _all(ctx: RepairContext) -> tuple[int, ...]:
    return tuple(range(ctx.site.data.x_train.shape[1]))


def baseline(ctx: RepairContext) -> Predictor:
    d = ctx.site.data
    return Predictor(fit(ctx.learner, d.x_train, d.y_train), _all(ctx))


def _use_deployment_slice(ctx: RepairContext) -> Predictor:
    d = ctx.site.data
    keep, take = ~ctx.where.mask(d.x_train), ctx.where.mask(d.x_deploy)
    return Predictor(fit(ctx.learner, np.vstack([d.x_train[keep], d.x_deploy[take]]),
                         np.concatenate([d.y_train[keep], d.y_deploy[take]])), _all(ctx))


def _collect_slice_rows(ctx: RepairContext) -> Predictor:
    d = ctx.site.data
    take = ctx.where.mask(d.x_deploy)
    x_new, y_new = ctx.site.acquire_training(ctx.where, 300)
    return Predictor(fit(ctx.learner, np.vstack([d.x_train, d.x_deploy[take], x_new]),
                         np.concatenate([d.y_train, d.y_deploy[take], y_new])), _all(ctx))


def _drop_suspect_feature(ctx: RepairContext) -> Predictor:
    columns = tuple(c for c in _all(ctx) if c != ctx.suspect_feature)
    d = ctx.site.data
    return Predictor(fit(ctx.learner, d.x_train[:, list(columns)], d.y_train), columns)


def _raise_capacity(ctx: RepairContext) -> Predictor:
    d = ctx.site.data
    return Predictor(fit(ctx.learner.high_capacity(), d.x_train, d.y_train), _all(ctx))


REPAIRS: dict[str, Callable[[RepairContext], Predictor]] = {
    "use_deployment_slice": _use_deployment_slice,
    "collect_slice_rows": _collect_slice_rows,
    "drop_suspect_feature": _drop_suspect_feature,
    "raise_capacity": _raise_capacity,
}

# Which model-side repair addresses each mechanism. Intrinsic difficulty has none, and silent
# replacement has none either: the information is gone, so the fix belongs upstream.
REPAIR_FOR: dict[Mechanism, str | None] = {
    Mechanism.INTRINSIC: None,
    Mechanism.LABEL: "use_deployment_slice",
    Mechanism.CONCEPT: "use_deployment_slice",
    Mechanism.COVARIATE: "collect_slice_rows",
    Mechanism.MISSING: None,
    Mechanism.SHORTCUT: "drop_suspect_feature",
    Mechanism.UNDERFIT: "raise_capacity",
    Mechanism.UNMODELLED: None,
}


def propose_repair(conclusion: Conclusion) -> str | None:
    """Choose a repair, or none.

    An unresolved cause does not always block action: when every mechanism still in the credible
    set calls for the same repair, that repair is proposed without claiming to know the cause.
    """
    if conclusion.verdict is Verdict.UNMODELLED:
        return None
    options = {REPAIR_FOR[m] for m in conclusion.credible_set}
    return options.pop() if len(options) == 1 else None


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


def audit_groups(x: FloatArray, where: Slice) -> dict[str, np.ndarray]:
    """Groups fixed before results are seen: everything, non-slice rows, feature halves."""
    inside = where.mask(x)
    groups = {"overall": np.ones(len(x), dtype=bool), "outside_slice": ~inside}
    for j in range(x.shape[1]):
        cut = np.median(x[:, j])
        groups[f"x{j}_low"], groups[f"x{j}_high"] = x[:, j] <= cut, x[:, j] > cut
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
    target = compare("target_slice", inside, cfg.alpha)
    masks = audit_groups(x, where)
    groups = tuple(compare(g, m, cfg.alpha / len(masks)) for g, m in masks.items())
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
