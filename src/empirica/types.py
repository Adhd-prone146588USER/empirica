"""Shared value types and the :class:`Site` contract.

A *site* is anything experiments can be run on. The real system under investigation and every
simulated twin implement the same protocol, so exactly the same experiment code produces the
observed outcome and the predicted outcome distribution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class Condition:
    """One threshold condition on one feature column."""

    feature: int
    op: str
    threshold: float

    def __post_init__(self) -> None:
        if self.op not in (">", "<="):
            raise ValueError(f"unsupported operator {self.op!r}")

    def mask(self, x: FloatArray) -> BoolArray:
        column = x[:, self.feature]
        return column > self.threshold if self.op == ">" else column <= self.threshold


@dataclass(frozen=True)
class Slice:
    """A conjunction of threshold conditions defining a subpopulation."""

    conditions: tuple[Condition, ...]

    def mask(self, x: FloatArray) -> BoolArray:
        out = np.ones(len(x), dtype=bool)
        for condition in self.conditions:
            out &= condition.mask(x)
        return out

    @property
    def features(self) -> frozenset[int]:
        return frozenset(c.feature for c in self.conditions)

    def describe(self, names: Sequence[str] | None = None) -> str:
        """Readable form, with real column names when given."""
        def name(j: int) -> str:
            return names[j] if names else f"x{j}"
        return " AND ".join(f"{name(c.feature)} {c.op} {c.threshold:.3f}"
                            for c in self.conditions)

    def to_list(self) -> list[dict[str, float | int | str]]:
        return [{"feature": c.feature, "op": c.op, "threshold": c.threshold}
                for c in self.conditions]

    @classmethod
    def from_list(cls, payload: Sequence[Mapping[str, Any]]) -> Slice:
        return cls(tuple(Condition(int(c["feature"]), str(c["op"]), float(c["threshold"]))
                         for c in payload))


@dataclass(frozen=True)
class SiteData:
    """Labelled data an investigator may read freely."""

    x_train: FloatArray
    y_train: IntArray
    x_deploy: FloatArray
    y_deploy: IntArray

    def __post_init__(self) -> None:
        if len(self.x_train) != len(self.y_train) or len(self.x_deploy) != len(self.y_deploy):
            raise ValueError("features and labels must have matching lengths")
        if self.x_train.shape[1] != self.x_deploy.shape[1]:
            raise ValueError("training and deployment data must share a schema")


class Site(Protocol):
    """Data plus the physical measurements that can be bought about it."""

    @property
    def data(self) -> SiteData: ...

    def audit_training_labels(self, rows: IntArray) -> IntArray:
        """Independently re-annotate training rows under the training-time definition."""
        ...

    def remeasure_deployment(self, rows: IntArray) -> FloatArray:
        """Re-measure the features of deployment rows at the source."""
        ...

    def acquire_training(self, where: Slice, n: int) -> tuple[FloatArray, IntArray]:
        """Collect ``n`` new rows in a slice through the *existing* training data process."""
        ...
