"""Benchmark case generator: population, faults and the metered environment.

Nothing in the investigation engine imports this module. The generator hands out two objects:
an :class:`Environment` (what an investigator may touch) and a :class:`SealedTruth` (evaluator
only). Fault *shapes* deliberately differ from those assumed by ``empirica.twin``: covariates are
correlated and non-Gaussian, the missed
interaction is three-way rather than pairwise, faults leak
past the slice boundary, and rates are drawn from different ranges.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np

from empirica.hypotheses import Mechanism
from empirica.types import BoolArray, Condition, FloatArray, IntArray, SiteData, Slice

N_FEATURES = 8


class Fault(StrEnum):
    """Concrete injected data-generating faults (finer than mechanisms)."""

    NONE = "none"
    INTRINSIC = "intrinsic"
    LABEL_RANDOM = "label_random"
    LABEL_SYSTEMATIC = "label_systematic"
    COVARIATE = "covariate"
    MISSING = "missing"
    SHORTCUT = "shortcut"
    CONCEPT_REVERSE = "concept_reverse"
    CONCEPT_DECOUPLE = "concept_decouple"
    UNDERFIT = "underfit"
    TRAIN_FEATURE = "train_feature_corruption"
    DEPLOY_LABEL_ERROR = "deploy_label_error"


FAULT_TO_MECHANISM: dict[Fault, Mechanism] = {
    Fault.NONE: Mechanism.INTRINSIC,
    Fault.INTRINSIC: Mechanism.INTRINSIC,
    Fault.LABEL_RANDOM: Mechanism.LABEL,
    Fault.LABEL_SYSTEMATIC: Mechanism.LABEL,
    Fault.COVARIATE: Mechanism.COVARIATE,
    Fault.MISSING: Mechanism.MISSING,
    Fault.SHORTCUT: Mechanism.SHORTCUT,
    Fault.CONCEPT_REVERSE: Mechanism.CONCEPT,
    Fault.CONCEPT_DECOUPLE: Mechanism.CONCEPT,
    Fault.UNDERFIT: Mechanism.UNDERFIT,
    Fault.TRAIN_FEATURE: Mechanism.UNMODELLED,
    Fault.DEPLOY_LABEL_ERROR: Mechanism.UNMODELLED,
}


@dataclass(frozen=True)
class Scenario:
    """One benchmark condition and what a correct investigator may conclude from it."""

    name: str
    faults: tuple[Fault, ...]
    withheld: tuple[str, ...] = ()
    equivalent: tuple[Mechanism, ...] = ()

    @property
    def truth(self) -> frozenset[Mechanism]:
        return frozenset(FAULT_TO_MECHANISM[f] for f in self.faults)

    @property
    def family(self) -> str:
        if len(self.faults) > 1:
            return "compound"
        if Fault.DEPLOY_LABEL_ERROR in self.faults:
            # No available experiment checks deployment labels, so this is expected to be
            # misread as concept change. It is reported separately and never averaged in.
            return "blind_spot"
        if Mechanism.UNMODELLED in self.truth:
            return "open_set"
        return "unidentifiable" if self.equivalent else "identifiable"


_LC = (Mechanism.LABEL, Mechanism.CONCEPT)
_MC = (Mechanism.MISSING, Mechanism.CONCEPT)

SCENARIOS: tuple[Scenario, ...] = (
    *(Scenario(str(f), (f,)) for f in Fault),
    Scenario("label_systematic__no_audit", (Fault.LABEL_SYSTEMATIC,), ("audit_labels",), _LC),
    Scenario("concept_reverse__no_audit", (Fault.CONCEPT_REVERSE,), ("audit_labels",), _LC),
    Scenario("missing__no_remeasure", (Fault.MISSING,), ("remeasure",), _MC),
    Scenario("concept_decouple__no_remeasure", (Fault.CONCEPT_DECOUPLE,), ("remeasure",), _MC),
    Scenario("label_random+shortcut", (Fault.LABEL_RANDOM, Fault.SHORTCUT)),
    Scenario("covariate+missing", (Fault.COVARIATE, Fault.MISSING)),
)


@dataclass(frozen=True)
class CaseConfig:
    n_train: int = 4000
    n_search: int = 2000
    n_experiment: int = 2500
    n_verify: int = 2500
    n_final: int = 8000


class ExperimentUnavailable(RuntimeError):
    """Raised when a withheld measurement is requested."""


@dataclass(frozen=True)
class _Labelled:
    x: FloatArray
    y: IntArray
    x_true: FloatArray
    y_true: IntArray


class World:
    """The hidden population. Constructed from a seed; never handed to the investigator."""

    def __init__(self, scenario: Scenario, seed: int) -> None:
        self.faults = frozenset(scenario.faults)
        rng = np.random.default_rng([seed, 11])
        roles = rng.permutation(N_FEATURES)
        self.a, self.b, self.c, self.d, self.e, self.f, self.proxy, self.idle = map(int, roles)
        load = rng.uniform(-0.5, 0.5, (N_FEATURES, 2))
        load[self.proxy] = 0.0
        self.load, self.unique = load, np.sqrt(1 - (load**2).sum(axis=1))
        self.shape = rng.permutation(["normal"] * 4 + ["heavy"] * 2 + ["skew"] * 2)
        self.sign = rng.choice([-1.0, 1.0], 6)
        self.weight = rng.uniform(0.85, 1.15, 6)
        self.where = self._make_slice(rng)
        self.thin = float(rng.uniform(0.02, 0.08) if Fault.COVARIATE in self.faults
                          else rng.uniform(0.65, 1.0))
        self.flip = float(rng.uniform(0.32, 0.48))
        self.replace = float(rng.uniform(0.8, 1.0))
        self.label_error = float(rng.uniform(0.01, 0.04))
        self.stale = float(rng.uniform(0.0, 0.04))
        self.annotator_error = float(rng.uniform(0.01, 0.04))
        self.donors = self.covariates(rng, 20_000)

    def covariates(self, rng: np.random.Generator, n: int) -> FloatArray:
        z = rng.normal(size=(n, 2)) @ self.load.T + rng.normal(size=(n, N_FEATURES)) * self.unique
        for j, shape in enumerate(self.shape):
            if j == self.proxy:
                continue
            if shape == "heavy":
                z[:, j] = np.sinh(z[:, j]) / 1.79
            elif shape == "skew":
                z[:, j] = (np.exp(0.6 * z[:, j]) - 1.197) / 0.788
        return np.asarray(z)

    def _make_slice(self, rng: np.random.Generator) -> Slice:
        x = self.covariates(rng, 40_000)
        ops = rng.choice([">", "<="], 2)
        q = rng.uniform(0.36, 0.46)
        for _ in range(20):
            cond = tuple(
                Condition(j, str(op), float(np.quantile(x[:, j], 1 - q if op == ">" else q)))
                for j, op in zip((self.a, self.b), ops, strict=True))
            support = Slice(cond).mask(x).mean()
            if 0.14 <= support <= 0.20:
                break
            q *= float(np.sqrt(0.17 / max(support, 0.01)))
            q = min(q, 0.8)
        return Slice(cond)

    def logit(self, x: FloatArray, inside: BoolArray, altered: bool = False) -> FloatArray:
        s, w = self.sign, self.weight
        c, d, e, f = (x[:, j] for j in (self.c, self.d, self.e, self.f))
        outside = 2.2 * s[0] * w[0] * c + 1.8 * s[1] * w[1] * d + 0.8 * s[2] * np.sin(1.5 * e)
        local = 1.4 * s[3] * w[3] * c + 3.6 * s[4] * w[4] * f * (-1.0 if altered else 1.0)
        if Fault.UNDERFIT in self.faults:
            local = 4.0 * s[5] * np.sign(d) * np.tanh(2.5 * c) * np.tanh(2.5 * f)
        if Fault.INTRINSIC in self.faults:
            local = 0.2 * local
        return np.asarray(np.where(inside, local, outside))

    def _affected(self, rng: np.random.Generator, inside: BoolArray) -> BoolArray:
        """Faults are leaky: 97% of slice rows and 2% of the others are touched."""
        u = rng.random(len(inside))
        return np.where(inside, u < 0.97, u < 0.02)

    def sample(self, rng: np.random.Generator, n: int, *, training: bool,
               only: Slice | None = None, clean: bool = False) -> _Labelled:
        """Draw ``n`` rows from the training or the deployment process."""
        x = self.covariates(rng, n * 3)
        if only is not None:
            pool = [x[only.mask(x)]]
            while sum(map(len, pool)) < n:
                z = self.covariates(rng, 10_000)
                pool.append(z[only.mask(z)])
            x = np.vstack(pool)[:n]
        elif training:
            inside = self.where.mask(x)
            x = x[~inside | (rng.random(len(x)) < self.thin)][:n]
        x = x[:n]
        inside = self.where.mask(x)
        touched = self._affected(rng, inside)
        altered = not training and Fault.CONCEPT_REVERSE in self.faults
        logit = self.logit(x, inside)
        if altered:
            logit = np.where(touched, self.logit(x, inside, altered=True), logit)
        y_true = (rng.random(len(x)) < 1 / (1 + np.exp(-logit))).astype(np.int64)

        x_true = x.copy()
        strong = training and Fault.SHORTCUT in self.faults
        proxy_gain = np.where(touched & strong, 1.3, 0.15)
        if not training and Fault.SHORTCUT in self.faults:
            proxy_gain = np.where(touched, 0.0, 0.15)
        scale = np.where(touched & strong, 0.75, 1.0)
        x_true[:, self.proxy] = proxy_gain * (2 * y_true - 1) + scale * x[:, self.proxy]

        x_rec, y_rec = x_true.copy(), y_true.copy()
        if not training and self.faults & {Fault.MISSING, Fault.CONCEPT_DECOUPLE}:
            hit = touched & (rng.random(len(x)) < self.replace)
            x_rec[hit, self.f] = rng.choice(self.donors[:, self.f], len(x))[hit]
            if Fault.CONCEPT_DECOUPLE in self.faults:
                # Same joint law as MISSING, but here the recorded value is the real one.
                x_true = x_rec.copy()
        if training:
            if Fault.TRAIN_FEATURE in self.faults:
                hit = touched & (rng.random(len(x)) < self.replace)
                x_rec[hit, self.f] = rng.choice(self.donors[:, self.f], len(x))[hit]
            if Fault.LABEL_RANDOM in self.faults:
                hit = touched & (rng.random(len(x)) < self.flip)
                y_rec[hit] = 1 - y_rec[hit]
            if Fault.LABEL_SYSTEMATIC in self.faults:
                wrong = self.logit(x, inside, altered=True)
                guess = (rng.random(len(x)) < 1 / (1 + np.exp(-wrong))).astype(np.int64)
                y_rec[touched] = guess[touched]
            noise = rng.random(len(x)) < self.label_error
            y_rec[noise] = 1 - y_rec[noise]
        elif not clean:
            if Fault.DEPLOY_LABEL_ERROR in self.faults:
                hit = touched & (rng.random(len(x)) < self.flip)
                y_rec[hit] = 1 - y_rec[hit]
        if not training:
            free = [j for j in range(N_FEATURES) if j not in (self.a, self.b)]
            for j in free:
                old = rng.random(len(x)) < self.stale
                x_rec[old, j] = rng.permutation(x_rec[:, j])[old]
        return _Labelled(x_rec, y_rec, x_true, y_true)


@dataclass(frozen=True)
class SealedTruth:
    """Evaluator-only. Never passed to any engine function."""

    scenario: Scenario
    seed: int
    where: Slice
    x_final: FloatArray
    y_final: IntArray


class Environment:
    """Investigator-facing view: readable data plus metered, revocable measurements."""

    def __init__(self, world: Population, config: CaseConfig, seed: int,
                 withheld: tuple[str, ...]) -> None:
        def draw(k: int) -> np.random.Generator:
            return np.random.default_rng([seed, k])

        train = world.sample(draw(1), config.n_train, training=True)
        search = world.sample(draw(2), config.n_search, training=False)
        experiment = world.sample(draw(3), config.n_experiment, training=False)
        verify = world.sample(draw(4), config.n_verify, training=False)
        self.withheld = withheld
        self.search = (search.x, search.y)
        self.verification = (verify.x, verify.y)
        self.usage: Counter[str] = Counter()
        self._data = SiteData(train.x, train.y, experiment.x, experiment.y)
        # One stream per measurement, so results do not depend on the order of experiments.
        audit_rng, measure_rng, acquire_rng = draw(5), draw(6), draw(7)
        scale = train.x.std(axis=0)

        # The hidden state is captured by closures instead of being stored as attributes, so a
        # stray attribute access cannot read it. This guards against mistakes, not malice.
        def audit(rows: IntArray) -> IntArray:
            y = train.y_true[rows].copy()
            slip = audit_rng.random(len(y)) < world.annotator_error
            y[slip] = 1 - y[slip]
            return y

        def remeasure(rows: IntArray) -> FloatArray:
            x = experiment.x_true[rows]
            return np.asarray(x + measure_rng.normal(0, 0.04, x.shape) * scale)

        def acquire(where: Slice, n: int) -> tuple[FloatArray, IntArray]:
            got = world.sample(acquire_rng, n, training=True, only=where)
            return got.x, got.y

        self._audit, self._remeasure, self._acquire = audit, remeasure, acquire

    @property
    def data(self) -> SiteData:
        return self._data

    def _charge(self, name: str, units: int) -> None:
        if name in self.withheld:
            raise ExperimentUnavailable(f"{name} is not available in this environment")
        self.usage[name] += units

    def audit_training_labels(self, rows: IntArray) -> IntArray:
        self._charge("audit_labels", len(rows))
        return self._audit(rows)

    def remeasure_deployment(self, rows: IntArray) -> FloatArray:
        self._charge("remeasure", len(rows))
        return self._remeasure(rows)

    def acquire_training(self, where: Slice, n: int) -> tuple[FloatArray, IntArray]:
        self._charge("acquire_train", n)
        return self._acquire(where, n)


class Population(Protocol):
    """What a hidden world must offer to back an :class:`Environment`."""

    where: Slice
    annotator_error: float

    def sample(self, rng: np.random.Generator, n: int, *, training: bool,
               only: Slice | None = None, clean: bool = False) -> _Labelled: ...


def make_case(scenario: Scenario, seed: int, config: CaseConfig | None = None,
              world: Population | None = None) -> tuple[Environment, SealedTruth]:
    """Build one case. The same arguments always give identical data."""
    config = config or CaseConfig()
    world = world or World(scenario, seed)
    final = world.sample(np.random.default_rng([seed, 9]), config.n_final, training=False,
                         clean=True)
    return (Environment(world, config, seed, scenario.withheld),
            SealedTruth(scenario, seed, world.where, final.x, final.y))
