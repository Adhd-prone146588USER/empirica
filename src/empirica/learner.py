"""Training recipes the engine can refit.

An investigation retrains the model hundreds of times on altered data, so it needs a *recipe*
(family plus hyper-parameters), not a fitted artefact. Recipes are plain data: nothing here loads
pickles or runs user code.
"""

from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass, replace
from typing import Any, ClassVar, Protocol

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from empirica.types import FloatArray, IntArray


class Model(Protocol):
    """Anything that yields class probabilities."""

    def predict_proba(self, x: FloatArray, /) -> FloatArray: ...


class Learner(Protocol):
    """A training recipe."""

    family: ClassVar[str]

    def build(self) -> Any:
        """An unfitted estimator with ``fit(x, y)`` and ``predict_proba(x)``."""
        ...

    def high_capacity(self) -> Learner:
        """The same family with clearly more capacity."""
        ...

    def variants(self) -> tuple[Learner, ...]:
        """Alternatives tried by the hyper-parameter repair."""
        ...

    def to_dict(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class LearnerConfig:
    """Histogram gradient boosting. The default, and the family used for benchmarks."""

    family: ClassVar[str] = "gradient_boosting"
    max_iter: int = 50
    max_leaf_nodes: int = 8
    learning_rate: float = 0.15
    max_bins: int = 32
    min_samples_leaf: int = 15

    def build(self) -> Any:
        return HistGradientBoostingClassifier(early_stopping=False, random_state=0,
                                              **asdict(self))

    def high_capacity(self) -> LearnerConfig:
        return replace(self, max_iter=round(self.max_iter * 1.2),
                       max_leaf_nodes=self.max_leaf_nodes * 4)

    def variants(self) -> tuple[Learner, ...]:
        return tuple(replace(self, max_leaf_nodes=leaves, learning_rate=rate, max_iter=trees)
                     for leaves, rate, trees in ((4, 0.1, 100), (16, 0.1, 80), (31, 0.05, 150)))

    def to_dict(self) -> dict[str, Any]:
        return {"family": self.family, **asdict(self)}


@dataclass(frozen=True)
class ForestConfig:
    """Random forest."""

    family: ClassVar[str] = "random_forest"
    n_estimators: int = 60
    max_depth: int = 6
    min_samples_leaf: int = 5

    def build(self) -> Any:
        return RandomForestClassifier(random_state=0, n_jobs=1, **asdict(self))

    def high_capacity(self) -> ForestConfig:
        return replace(self, n_estimators=self.n_estimators * 2, max_depth=self.max_depth * 2 + 4,
                       min_samples_leaf=2)

    def variants(self) -> tuple[Learner, ...]:
        return tuple(replace(self, max_depth=d, min_samples_leaf=m)
                     for d, m in ((4, 10), (10, 5), (16, 2)))

    def to_dict(self) -> dict[str, Any]:
        return {"family": self.family, **asdict(self)}


@dataclass(frozen=True)
class LogisticConfig:
    """Standardised logistic regression. "More capacity" means switching to boosted trees."""

    family: ClassVar[str] = "logistic_regression"
    c: float = 1.0

    def build(self) -> Any:
        return make_pipeline(StandardScaler(), LogisticRegression(C=self.c, max_iter=500))

    def high_capacity(self) -> Learner:
        return LearnerConfig()

    def variants(self) -> tuple[Learner, ...]:
        return tuple(replace(self, c=c) for c in (0.01, 0.1, 10.0))

    def to_dict(self) -> dict[str, Any]:
        return {"family": self.family, **asdict(self)}


@dataclass(frozen=True)
class MLPConfig:
    """Small PyTorch multilayer perceptron. Needs the ``torch`` extra."""

    family: ClassVar[str] = "pytorch_mlp"
    hidden: int = 32
    layers: int = 2
    epochs: int = 15
    learning_rate: float = 0.01
    weight_decay: float = 1e-4
    batch_size: int = 256

    def build(self) -> Any:
        from empirica.torch_models import TabularMLP

        return TabularMLP(**asdict(self))

    def high_capacity(self) -> MLPConfig:
        return replace(self, hidden=self.hidden * 4, epochs=round(self.epochs * 1.5))

    def variants(self) -> tuple[Learner, ...]:
        return tuple(replace(self, hidden=h, weight_decay=w)
                     for h, w in ((16, 1e-3), (64, 1e-4), (64, 1e-2)))

    def to_dict(self) -> dict[str, Any]:
        return {"family": self.family, **asdict(self)}


FAMILIES: dict[str, type[Any]] = {
    c.family: c for c in (LearnerConfig, ForestConfig, LogisticConfig, MLPConfig)}


def available_families() -> dict[str, bool]:
    """Every known family and whether its dependencies are installed."""
    torch = importlib.util.find_spec("torch") is not None
    return {name: torch or name != MLPConfig.family for name in FAMILIES}


# Upper limits keep a submitted recipe from turning into a denial of service.
_LIMITS: dict[str, tuple[float, float]] = {
    "max_iter": (1, 500), "max_leaf_nodes": (2, 255), "learning_rate": (1e-4, 1.0),
    "max_bins": (2, 255), "min_samples_leaf": (1, 1000), "n_estimators": (1, 500),
    "max_depth": (1, 32), "c": (1e-6, 1e6), "hidden": (1, 512), "layers": (1, 6),
    "epochs": (1, 200), "weight_decay": (0.0, 10.0), "batch_size": (8, 8192)}


def learner_from_dict(payload: dict[str, Any]) -> Learner:
    """Build a recipe from untrusted JSON, rejecting unknown keys and extreme values."""
    values = dict(payload)
    family = values.pop("family", None)
    if not isinstance(family, str) or family not in FAMILIES:
        raise ValueError(f"unknown model family {family!r}; choose from {sorted(FAMILIES)}")
    if not available_families()[family]:
        raise ValueError(f"model family {family!r} needs an optional dependency that is missing")
    cls = FAMILIES[family]
    defaults = asdict(cls())
    unknown = set(values) - set(defaults)
    if unknown:
        raise ValueError(f"unknown settings for {family}: {sorted(unknown)}")
    clean: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{key} must be a number")
        low, high = _LIMITS[key]
        if not low <= value <= high:
            raise ValueError(f"{key} must be between {low:g} and {high:g}")
        whole = isinstance(defaults[key], int)
        if whole and value != int(value):
            raise ValueError(f"{key} must be a whole number")
        clean[key] = int(value) if whole else float(value)
    learner: Learner = cls(**clean)
    return learner


class ConstantModel:
    """Fallback used when a training set contains a single class."""

    def __init__(self, probability: float) -> None:
        self.probability = probability

    def predict_proba(self, x: FloatArray) -> FloatArray:
        p = np.full(len(x), self.probability)
        return np.column_stack([1.0 - p, p])


def fit(config: Learner, x: FloatArray, y: IntArray) -> Model:
    """Fit a recipe. Deterministic for a given input."""
    if len(x) == 0:
        raise ValueError("cannot fit on an empty training set")
    if y.min() == y.max():
        return ConstantModel(float(y[0]))
    model: Model = config.build().fit(x, y)
    return model


def proba(model: Model, x: FloatArray) -> FloatArray:
    return np.asarray(model.predict_proba(x)[:, 1], dtype=np.float64)


def errors(model: Model, x: FloatArray, y: IntArray) -> FloatArray:
    return np.asarray((proba(model, x) > 0.5).astype(np.int64) != y, dtype=np.float64)
