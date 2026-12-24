"""The learner under investigation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Protocol

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from empirica.types import FloatArray, IntArray


@dataclass(frozen=True)
class LearnerConfig:
    """Hyper-parameters of the histogram gradient-boosting learner."""

    max_iter: int = 50
    max_leaf_nodes: int = 8
    learning_rate: float = 0.15
    max_bins: int = 32
    min_samples_leaf: int = 15

    def high_capacity(self) -> LearnerConfig:
        return replace(self, max_iter=round(self.max_iter * 1.2),
                       max_leaf_nodes=self.max_leaf_nodes * 4)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


class Model(Protocol):
    """Anything that yields class probabilities."""

    def predict_proba(self, x: FloatArray, /) -> FloatArray: ...


class ConstantModel:
    """Fallback used when a training set contains a single class."""

    def __init__(self, probability: float) -> None:
        self.probability = probability

    def predict_proba(self, x: FloatArray) -> FloatArray:
        p = np.full(len(x), self.probability)
        return np.column_stack([1.0 - p, p])


def fit(config: LearnerConfig, x: FloatArray, y: IntArray) -> Model:
    if len(x) == 0:
        raise ValueError("cannot fit on an empty training set")
    if y.min() == y.max():
        return ConstantModel(float(y[0]))
    model: Model = HistGradientBoostingClassifier(
        early_stopping=False, random_state=0, **config.to_dict()).fit(x, y)
    return model


def proba(model: Model, x: FloatArray) -> FloatArray:
    return np.asarray(model.predict_proba(x)[:, 1], dtype=np.float64)


def errors(model: Model, x: FloatArray, y: IntArray) -> FloatArray:
    return np.asarray((proba(model, x) > 0.5).astype(np.int64) != y, dtype=np.float64)
