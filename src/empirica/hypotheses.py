"""Structured, falsifiable hypotheses about why a slice fails."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Mechanism(StrEnum):
    INTRINSIC = "intrinsic_difficulty"
    LABEL = "training_label_corruption"
    COVARIATE = "under_representation"
    MISSING = "silent_feature_replacement"
    SHORTCUT = "shortcut_dependence"
    CONCEPT = "concept_change"
    UNDERFIT = "insufficient_capacity"
    UNMODELLED = "none_of_the_above"


@dataclass(frozen=True, order=True)
class Compound:
    """Two mechanisms acting together in one slice."""

    parts: tuple[Mechanism, Mechanism]

    def __post_init__(self) -> None:
        if self.parts != tuple(sorted(set(self.parts))) or len(self.parts) != 2:
            raise ValueError("a compound needs two different mechanisms in sorted order")

    @classmethod
    def of(cls, a: Mechanism, b: Mechanism) -> Compound:
        first, second = sorted((a, b))
        return cls((first, second))

    def __str__(self) -> str:
        return " + ".join(self.parts)


Cause = Mechanism | Compound


def parts_of(cause: Cause) -> frozenset[Mechanism]:
    """The single mechanisms a cause consists of."""
    return frozenset(cause.parts if isinstance(cause, Compound) else (cause,))


class Effect(StrEnum):
    """Direction an experiment outcome is predicted to move, relative to no effect."""

    IMPROVES = "slice error falls"
    NONE = "no material change"
    HIGH = "high rate"
    LOW = "low or background rate"
    VARIES = "depends on the variant"


@dataclass(frozen=True)
class Hypothesis:
    """A mechanism, its claim, and what it says each decisive experiment will show.

    The qualitative ``predictions`` are documentation and are checked against simulation in the
    tests. Inference never reads them: it uses the simulated outcome distributions.
    """

    mechanism: Mechanism
    claim: str
    predictions: dict[str, Effect]


_I, _N, _H, _L, _V = Effect.IMPROVES, Effect.NONE, Effect.HIGH, Effect.LOW, Effect.VARIES

HYPOTHESES: dict[Mechanism, Hypothesis] = {
    h.mechanism: h
    for h in (
        Hypothesis(
            Mechanism.INTRINSIC,
            "Labels in the slice are inherently hard to predict from these features; "
            "no change to data or model will remove the error.",
            {"train_holdout": _H, "refit_deploy": _N, "acquire_train": _N, "raise_capacity": _N,
             "audit_labels": _L, "remeasure": _L},
        ),
        Hypothesis(
            Mechanism.LABEL,
            "Training labels in the slice were recorded incorrectly; deployment labels are right.",
            {"refit_deploy": _I, "acquire_train": _N, "raise_capacity": _N,
             "audit_labels": _H, "remeasure": _L},
        ),
        Hypothesis(
            Mechanism.COVARIATE,
            "The slice is so rare in training that its local rule was never learned.",
            {"refit_deploy": _I, "acquire_train": _I, "raise_capacity": _N,
             "audit_labels": _L, "remeasure": _L},
        ),
        Hypothesis(
            Mechanism.MISSING,
            "A feature is silently replaced by imputed values in the slice at deployment.",
            {"refit_deploy": _V, "acquire_train": _N, "raise_capacity": _N,
             "audit_labels": _L, "remeasure": _H},
        ),
        Hypothesis(
            Mechanism.SHORTCUT,
            "In training the slice contains a proxy feature whose link to the label is absent "
            "at deployment.",
            {"train_holdout": _L, "ablate_feature": _I, "refit_deploy": _I, "acquire_train": _N,
             "audit_labels": _L, "remeasure": _L},
        ),
        Hypothesis(
            Mechanism.CONCEPT,
            "The relation between features and label in the slice differs at deployment.",
            {"refit_deploy": _V, "acquire_train": _N, "raise_capacity": _N,
             "audit_labels": _L, "remeasure": _L},
        ),
        Hypothesis(
            Mechanism.UNDERFIT,
            "The slice follows an interaction that the current model is too small to represent.",
            {"train_holdout": _H, "raise_capacity": _I, "audit_labels": _L, "remeasure": _L},
        ),
    )
}

MODELLED: tuple[Mechanism, ...] = tuple(HYPOTHESES)
