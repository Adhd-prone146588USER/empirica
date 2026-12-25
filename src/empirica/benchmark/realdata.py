"""Semi-synthetic tracks: faults installed in the rows of real public datasets.

Covariates, their dependence and (outside injected faults) the labels are real, so nothing about
the population matches the engine's assumptions by construction. Files are downloaded on
demand and checked against a pinned hash; they are not redistributed with the package.
"""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from empirica.benchmark.generator import SCENARIOS, CaseConfig, Fault, Scenario, _Labelled
from empirica.types import Condition, FloatArray, IntArray, Slice


def _housing(f: pd.DataFrame) -> tuple[FloatArray, IntArray]:
    """Eight numeric features. Target: district value above the median."""
    f = f.dropna()
    x = np.column_stack([
        f.longitude, f.latitude, f.housing_median_age, np.log(f.median_income),
        np.log(f.total_rooms / f.households), np.log(f.total_bedrooms / f.total_rooms),
        np.log(f.population / f.households), np.log(f.households)]).astype(float)
    return x, (f.median_house_value > f.median_house_value.median()).to_numpy().astype(np.int64)


def _adult(f: pd.DataFrame) -> tuple[FloatArray, IntArray]:
    """Nine numeric or binary features. Target: income above $50,000 (24% positive)."""
    x = np.column_stack([
        f[0], np.log(f[2]), f[12], f[4], np.log1p(f[10]), np.log1p(f[11]),
        f[5].eq("Married-civ-spouse"), f[9].eq("Male"),
        f[6].isin(["Exec-managerial", "Prof-specialty"])]).astype(float)
    return x, f[14].eq(">50K").to_numpy().astype(np.int64)


@dataclass(frozen=True)
class RealDataset:
    """A public dataset: where it lives, how to read it, and which columns play which role."""

    name: str
    url: str
    sha256: str
    header: bool
    read: Callable[[pd.DataFrame], tuple[FloatArray, IntArray]]
    key_feature: int  # the feature that label rules and replacement faults act on
    slice_features: tuple[int, ...]


DATASETS: dict[str, RealDataset] = {d.name: d for d in (
    RealDataset(
        "housing",
        "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv",
        "8a3727f4cf54ac1a327f69b1d5b4db54c5834ea81c6e4efc0d163300022a685e",
        True, _housing, 3, (0, 1, 2, 4, 5, 6, 7)),
    RealDataset(
        "adult",
        "https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv",
        "21e0ea2f925a00338929a8c86c27354c72ac1c79819bcca81c7d91c3d64218c2",
        False, _adult, 3, (0, 1, 2, 6, 7, 8)),
)}
SUPPORTED_FAULTS = frozenset({
    Fault.NONE, Fault.INTRINSIC, Fault.LABEL_RANDOM, Fault.LABEL_SYSTEMATIC, Fault.MISSING,
    Fault.SHORTCUT, Fault.CONCEPT_REVERSE, Fault.CONCEPT_DECOUPLE, Fault.TRAIN_FEATURE,
    Fault.DEPLOY_LABEL_ERROR})
# The housing file has 20,433 complete rows; this leaves about 4,900 in reserve for data collection.
REAL_CASE = CaseConfig(n_final=4500)
REAL_SCENARIOS: tuple[Scenario, ...] = tuple(
    s for s in SCENARIOS if set(s.faults) <= SUPPORTED_FAULTS and len(s.faults) == 1)


def fetch(name: str, cache: Path) -> Path:
    """Download a dataset if needed and verify its hash."""
    dataset = DATASETS[name]
    path = cache / f"{name}.csv"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(dataset.url, timeout=60) as response:
            path.write_bytes(response.read())
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != dataset.sha256:
        raise ValueError(f"{path} has unexpected hash {found}")
    return path


def load(name: str, path: Path) -> tuple[FloatArray, IntArray]:
    dataset = DATASETS[name]
    return dataset.read(pd.read_csv(path, header=0 if dataset.header else None))


class RealWorld:
    """Serves disjoint real rows and installs faults. Interface-compatible with ``World``."""

    def __init__(self, scenario: Scenario, seed: int, path: Path, name: str = "housing") -> None:
        self.dataset = DATASETS[name]
        self.faults = frozenset(scenario.faults)
        if not self.faults <= SUPPORTED_FAULTS:
            raise ValueError(f"{scenario.name} is not supported on real data")
        rng = np.random.default_rng([seed, 21])
        x, y = load(name, path)
        order = rng.permutation(len(y))
        self._x, self._y = x[order], y[order]
        self._x = np.column_stack([self._x, rng.normal(size=len(y))])  # potential proxy column
        self._free = np.ones(len(y), dtype=bool)
        self.proxy, self.f = x.shape[1], self.dataset.key_feature
        self.flip = float(rng.uniform(0.32, 0.48))
        self.replace = float(rng.uniform(0.8, 1.0))
        self.label_error = float(rng.uniform(0.01, 0.04))
        self.stale = float(rng.uniform(0.0, 0.04))
        self.annotator_error = float(rng.uniform(0.01, 0.04))
        self.where = self._make_slice(rng)
        inside = self.where.mask(self._x)
        self._cut = float(np.median(self._x[inside, self.f]))

    def _make_slice(self, rng: np.random.Generator) -> Slice:
        candidates = self.dataset.slice_features
        for _ in range(2000):
            a, b = rng.choice(candidates, 2, replace=False)
            q = rng.uniform(0.35, 0.50)
            cond = []
            for j in (int(a), int(b)):
                op = str(rng.choice([">", "<="]))
                cond.append(Condition(j, op, float(np.quantile(
                    self._x[:, j], 1 - q if op == ">" else q))))
            where = Slice(tuple(cond))
            inside = where.mask(self._x)
            # Reject slices with one-sided labels, where no local rule exists to break.
            if 0.13 <= inside.mean() <= 0.22 and 0.25 <= self._y[inside].mean() <= 0.75:
                return where
        raise ValueError("no suitable slice found in this dataset")

    def _altered(self, x: FloatArray, y: IntArray) -> IntArray:
        """Different local rule: the label convention reverses above a cut in the key feature."""
        return np.where(x[:, self.f] > self._cut, 1 - y, y)

    def sample(self, rng: np.random.Generator, n: int, *, training: bool,
               only: Slice | None = None, clean: bool = False) -> _Labelled:
        pool = np.flatnonzero(self._free & (only.mask(self._x) if only else True))
        if only is not None:
            # Newly "collected" rows come from the reserve no evaluation split uses. The reserve
            # is finite, so small slices are topped up by resampling it.
            if len(pool) == 0:
                raise ValueError("no unused real rows fall in the requested slice")
            rows = rng.choice(pool, n, replace=len(pool) < n)
        elif len(pool) < n:
            raise ValueError(f"only {len(pool)} unused real rows remain; {n} requested")
        else:
            rows = pool[:n]
            self._free[rows] = False
        x, y = self._x[rows].copy(), self._y[rows].copy()
        inside = self.where.mask(x)
        u = rng.random(n)
        touched = np.where(inside, u < 0.97, u < 0.02)
        if Fault.INTRINSIC in self.faults:
            coin = rng.integers(0, 2, n)
            y = np.where(inside & (rng.random(n) < 0.8), coin, y)
        if not training and Fault.CONCEPT_REVERSE in self.faults:
            y = np.where(touched, self._altered(x, y), y)
        strong = Fault.SHORTCUT in self.faults and training
        gain = np.where(touched & strong, 1.3, 0.15)
        if Fault.SHORTCUT in self.faults and not training:
            gain = np.where(touched, 0.0, 0.15)
        x[:, self.proxy] = gain * (2 * y - 1) + np.where(touched & strong, 0.75, 1.0) * x[
            :, self.proxy]
        x_true, y_true = x.copy(), y.copy()
        if not training and self.faults & {Fault.MISSING, Fault.CONCEPT_DECOUPLE}:
            hit = touched & (rng.random(n) < self.replace)
            x[hit, self.f] = rng.choice(self._x[:, self.f], n)[hit]
            if Fault.CONCEPT_DECOUPLE in self.faults:
                x_true = x.copy()
        if training:
            if Fault.TRAIN_FEATURE in self.faults:
                hit = touched & (rng.random(n) < self.replace)
                x[hit, self.f] = rng.choice(self._x[:, self.f], n)[hit]
            if Fault.LABEL_RANDOM in self.faults:
                y = np.where(touched & (rng.random(n) < self.flip), 1 - y, y)
            if Fault.LABEL_SYSTEMATIC in self.faults:
                y = np.where(touched, self._altered(x, y), y)
            y = np.where(rng.random(n) < self.label_error, 1 - y, y)
        else:
            if Fault.DEPLOY_LABEL_ERROR in self.faults and not clean:
                y = np.where(touched & (rng.random(n) < self.flip), 1 - y, y)
            for j in range(x.shape[1]):
                if j not in self.where.features:
                    old = rng.random(n) < self.stale
                    x[old, j] = rng.permutation(x[:, j])[old]
        return _Labelled(x, y.astype(np.int64), x_true, y_true.astype(np.int64))
