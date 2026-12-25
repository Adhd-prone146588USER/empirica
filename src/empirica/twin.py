"""Simulated twins: the investigator's own data with one hypothesised fault installed.

For each hypothesis we build many small counterfactual worlds from *observed* data only. A label
model is fitted to that data, fresh labels are drawn from it, the hypothesised fault is installed
in the slice at a randomly drawn severity, and the normal experiment code is run. The outcomes are
draws from the prior predictive distribution of every experiment under that hypothesis.

Every twin also carries background imperfections (some annotation error, stale features, uneven
sampling). Without them, an ordinary 3% labelling error would look like proof of corruption.

A fault that would not have produced *this* failure is not an explanation of it. Many candidate
worlds are therefore drawn per hypothesis, one cheap fit each, and only those that best reproduce
the observed slice error, slice frequency and association drift go on to the full set of
experiments (rejection-style approximate Bayesian computation).

Surviving worlds must also pass a but-for test: rebuilt without the fault, the same world must
have clearly lower slice error. Otherwise a fault too weak to matter would count as a cause of any
failure, and "nothing is broken here" could never be distinguished from it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np

from empirica.experiments import (
    EXPERIMENTS,
    OBSERVATIONS,
    EmptySliceError,
    Workbench,
    to_scale,
)
from empirica.hypotheses import MODELLED, Cause, Compound, Mechanism, parts_of
from empirica.learner import Learner, LearnerConfig, Model, fit, proba
from empirica.types import BoolArray, FloatArray, IntArray, Site, SiteData, Slice

OUTCOMES: tuple[str, ...] = (*OBSERVATIONS, *EXPERIMENTS)


@dataclass(frozen=True)
class NuisancePrior:
    """Ranges for background imperfections present under every hypothesis."""

    label_error: tuple[float, float] = (0.0, 0.05)
    stale_rate: tuple[float, float] = (0.0, 0.05)
    slice_thinning: tuple[float, float] = (0.45, 1.05)
    annotator_error: float = 0.03
    measurement_noise: float = 0.05


def _logit(p: FloatArray) -> FloatArray:
    p = np.clip(p, 0.02, 0.98)
    return np.asarray(np.log(p / (1 - p)))


def _draw(rng: np.random.Generator, logit: FloatArray) -> IntArray:
    return np.asarray(rng.random(len(logit)) < 1 / (1 + np.exp(-logit)), dtype=np.int64)


class LabelModels:
    """Plug-in estimates of ``P(y|x)``: one model outside the slice, local models inside it.

    A single global model smooths the slice's own rule away, and twins built on it cannot
    reproduce the failure. Local fits on a few hundred rows are still too flat, which the
    ``sharpness`` prior in :class:`TwinSite` compensates for.
    """

    def __init__(self, data: SiteData, where: Slice, learner: Learner) -> None:
        self.data, self.where = data, where
        self.train_in, self.deploy_in = where.mask(data.x_train), where.mask(data.x_deploy)
        # Small boosted trees describe the slice whatever the investigated model is.
        self._learner = LearnerConfig(max_iter=30, max_leaf_nodes=6)
        self.outside: Model = fit(LearnerConfig(), data.x_train[~self.train_in],
                                  data.y_train[~self.train_in])
        self._xd, self._yd = data.x_deploy[self.deploy_in], data.y_deploy[self.deploy_in]
        self.as_deployed: Model = fit(self._learner, self._xd, self._yd)
        enough = self.train_in.sum() >= 60
        self.as_trained: Model = (
            fit(self._learner, data.x_train[self.train_in], data.y_train[self.train_in])
            if enough else self.as_deployed)
        self._without: dict[int, Model] = {}
        probe = np.maximum(_slice_importance(self.as_trained, self._xd),
                           _slice_importance(self.as_deployed, self._xd))
        self.influence = probe / probe.sum()

    def without(self, feature: int) -> Model:
        """Deployment slice model that cannot see one feature."""
        if feature not in self._without:
            x = self._xd.copy()
            x[:, feature] = 0.0
            self._without[feature] = fit(self._learner, x, self._yd)
        return self._without[feature]


def _slice_importance(model: Model, x: FloatArray) -> FloatArray:
    """Mean change in slice predictions when a feature is reversed within the slice."""
    base = proba(model, x)
    out = np.empty(x.shape[1])
    for j in range(x.shape[1]):
        z = x.copy()
        z[:, j] = z[::-1, j]
        out[j] = np.abs(proba(model, z) - base).mean()
    return out + 1e-3


class TwinSite:
    """A simulated world that satisfies the ``Site`` protocol."""

    def __init__(self, models: LabelModels, cause: Cause, rng: np.random.Generator,
                 nuisance: NuisancePrior, *, installed: bool = True) -> None:
        self.parts = parts_of(cause)
        self.rng, self.models, self.nuisance = rng, models, nuisance
        self.where, self.installed = models.where, installed
        self._configure()
        data = models.data
        n_train, n_deploy = len(data.y_train), len(data.y_deploy)

        x_deploy = self._pool(n_deploy, keep=1.0)
        thin = rng.uniform(*nuisance.slice_thinning)
        rare = float(np.exp(rng.uniform(np.log(0.01), np.log(0.3))))
        if self._has(Mechanism.COVARIATE):
            thin = rare
        x_train = self._pool(n_train, keep=thin)
        self._x_deploy_true = x_deploy
        x_train, self._y_train_true, y_train = self._training_labels(x_train)
        y_deploy = self._deployment_labels(x_deploy)
        self._data = SiteData(x_train, y_train, self._corrupt_deployment(x_deploy), y_deploy)

    @property
    def data(self) -> SiteData:
        return self._data

    def _has(self, mechanism: Mechanism) -> bool:
        return self.installed and mechanism in self.parts

    def _configure(self) -> None:
        """Draw the severity and variant of the installed fault."""
        rng, models = self.rng, self.models
        d = models.data.x_train.shape[1]
        order = rng.choice(d, min(d, 2), replace=False, p=models.influence)
        # Each part of a compound acts on its own feature.
        self.feature = {m: int(order[min(k, len(order) - 1)])
                        for k, m in enumerate(sorted(self.parts))}
        self.variant = str(rng.choice(["reflect", "reverse_side", "diffuse"]))
        self.side_quantile = float(rng.uniform(0.2, 0.8))
        self.flip_rate = float(rng.uniform(0.25, 0.50))
        self.replace_rate = float(rng.uniform(0.6, 1.0))
        self.sharpness = float(rng.uniform(0.8, 3.0))
        self.flatten = float(rng.uniform(0.0, 3.0))
        self.gain = float(rng.uniform(1.5, 3.5))
        self.proxy = float(rng.uniform(0.8, 1.8))
        pair = rng.choice(d, 2, replace=False)
        self.pair = (int(pair[0]), int(pair[1]))
        self.label_error = float(rng.uniform(*self.nuisance.label_error))
        self.stale_rate = float(rng.uniform(*self.nuisance.stale_rate))
        x = models.data.x_deploy
        self._mid = np.median(x[models.deploy_in], axis=0)
        self._scale = models.data.x_train.std(axis=0) + 1e-9
        self._cut = np.quantile(x[models.deploy_in], self.side_quantile, axis=0)

    def _pool(self, n: int, keep: float) -> FloatArray:
        """Resample covariates; slice rows come from deployment, thinned by ``keep``."""
        data, models, rng = self.models.data, self.models, self.rng
        share = models.deploy_in.mean() * keep
        share = share / (share + 1 - models.deploy_in.mean())
        n_in = int(rng.binomial(n, min(share, 0.95)))
        inside = np.flatnonzero(models.deploy_in)
        outside = np.flatnonzero(~models.train_in)
        x = np.vstack([data.x_deploy[rng.choice(inside, n_in)],
                       data.x_train[rng.choice(outside, n - n_in)]])
        # Small jitter on free features so bootstrap duplicates are not exact copies.
        jitter = rng.normal(0, 0.05, x.shape) * self._scale
        jitter[:, list(self.where.features)] = 0.0
        return np.asarray((x + jitter)[rng.permutation(n)])

    def _altered_logit(self, x: FloatArray, inside: BoolArray, feature: int) -> FloatArray:
        """A different but still systematic label relation inside the slice.

        ``reflect`` reverses the role of one feature; ``reverse_side`` inverts the relation on
        one side of a cut in that feature.
        """
        if self.variant == "reflect":
            z = x.copy()
            z[:, feature] = 2 * self._mid[feature] - z[:, feature]
            return self._base_logit(z, inside)
        logit = self._base_logit(x, inside)
        return np.where(x[:, feature] > self._cut[feature], -logit, logit)

    def _base_logit(self, x: FloatArray, inside: BoolArray) -> FloatArray:
        """Correct label relation for this world before any fault."""
        m = self.models
        logit = _logit(proba(m.outside, x))
        if not inside.any():
            return logit
        z = x[inside]
        if Mechanism.SHORTCUT in self.parts:
            shortcut = self.feature[Mechanism.SHORTCUT]
            z = z.copy()
            z[:, shortcut] = 0.0
            local = _logit(proba(m.without(shortcut), z))
        elif self._has(Mechanism.UNDERFIT):
            a, b = self.pair
            local = self.gain * np.sign(z[:, a] - self._mid[a]) * np.sign(z[:, b] - self._mid[b])
        elif self.parts & {Mechanism.CONCEPT, Mechanism.MISSING}:
            local = _logit(proba(m.as_trained, z))
        else:
            local = _logit(proba(m.as_deployed, z))
        if Mechanism.INTRINSIC in self.parts:
            local = self.flatten * local
        elif not self._has(Mechanism.UNDERFIT):
            local = self.sharpness * local
        logit[inside] = local
        return logit

    def _training_labels(self, x: FloatArray) -> tuple[FloatArray, IntArray, IntArray]:
        """Return features, correct labels and *recorded* labels of a training-process sample."""
        rng = self.rng
        inside = self.where.mask(x)
        y = _draw(rng, self._base_logit(x, inside))
        if self._has(Mechanism.SHORTCUT):
            j = self.feature[Mechanism.SHORTCUT]
            x = x.copy()
            x[inside, j] = self._mid[j] + self._scale[j] * (
                self.proxy * (2 * y[inside] - 1) + rng.normal(0, 0.7, int(inside.sum())))
        recorded = y.copy()
        if self._has(Mechanism.LABEL):
            if self.variant != "diffuse":
                wrong_rule = _draw(rng, self._altered_logit(
                    x, inside, self.feature[Mechanism.LABEL]))
                recorded[inside] = wrong_rule[inside]
            else:
                flip = inside & (rng.random(len(y)) < self.flip_rate)
                recorded[flip] = 1 - recorded[flip]
        noise = rng.random(len(y)) < self.label_error
        recorded[noise] = 1 - recorded[noise]
        return x, y, recorded

    def _deployment_labels(self, x: FloatArray) -> IntArray:
        inside = self.where.mask(x)
        logit = self._base_logit(x, inside)
        if self._has(Mechanism.CONCEPT):
            j = self.feature[Mechanism.CONCEPT]
            if self.variant == "diffuse":  # the feature stops mattering
                z = x.copy()
                z[:, j] = self.rng.permutation(z[:, j])
                changed = self._base_logit(z, inside)
            else:
                changed = self._altered_logit(x, inside, j)
            logit = np.where(inside, changed, logit)
        return _draw(self.rng, logit)

    def _corrupt_deployment(self, x: FloatArray) -> FloatArray:
        rng, out = self.rng, x.copy()
        inside = self.where.mask(x)
        if self._has(Mechanism.SHORTCUT):
            j = self.feature[Mechanism.SHORTCUT]
            values = self._mid[j] + self._scale[j] * rng.normal(size=len(x))
            out[inside, j] = values[inside]
            self._x_deploy_true = out.copy()
        if self._has(Mechanism.MISSING):
            j = self.feature[Mechanism.MISSING]
            hit = inside & (rng.random(len(x)) < self.replace_rate)
            out[hit, j] = rng.permutation(x[:, j])[hit]
        free = [j for j in range(x.shape[1]) if j not in self.where.features]
        stale = rng.random((len(x), len(free))) < self.stale_rate
        for i, j in enumerate(free):
            out[stale[:, i], j] = rng.permutation(x[:, j])[stale[:, i]]
        return out

    def audit_training_labels(self, rows: IntArray) -> IntArray:
        y = self._y_train_true[rows].copy()
        slip = self.rng.random(len(y)) < self.nuisance.annotator_error
        y[slip] = 1 - y[slip]
        return y

    def remeasure_deployment(self, rows: IntArray) -> FloatArray:
        x = self._x_deploy_true[rows]
        return np.asarray(x + self.rng.normal(0, self.nuisance.measurement_noise, x.shape)
                          * self._scale)

    def acquire_training(self, where: Slice, n: int) -> tuple[FloatArray, IntArray]:
        inside = np.flatnonzero(self.models.deploy_in)
        x = self.models.data.x_deploy[self.rng.choice(inside, n)]
        x, _, recorded = self._training_labels(x)
        return x, recorded


def outcome_vector(bench: Workbench, names: tuple[str, ...] = OUTCOMES) -> FloatArray:
    """Run every named experiment and return outcomes on the modelling scale."""
    observed = bench.observe()
    return np.array([observed[n] if n in observed
                     else to_scale(n, EXPERIMENTS[n].run(bench).value) for n in names])


# Sampling noise of each observed summary, used only to weigh mismatches against each other.
MATCH_SCALE = np.array([0.03, 0.20, 0.20])


def reproduces(bench: Workbench, target: FloatArray) -> float:
    """Squared standardised distance between a twin's failure and the observed one."""
    got = np.array(list(bench.observe().values()))
    return float((((got - target) / MATCH_SCALE) ** 2).sum())


def _distance(build: Callable[..., Workbench], r: int, target: FloatArray) -> float:
    """Distance of candidate ``r``, or infinity if its fault emptied the slice.

    A fault that acts on a feature defining the slice can move rows out of it. Such a world does
    not contain the failure at all, so it is discarded like any other mismatch.
    """
    try:
        return reproduces(build(r), target)
    except EmptySliceError:
        return float("inf")


def _causal_first(ranked: list[int], worlds: int,
                  build: Callable[..., Workbench]) -> list[int]:
    """Order worlds so those whose fault materially raises slice error come first."""
    passed: list[int] = []
    failed: list[int] = []
    for r in ranked:
        try:
            effect = float(build(r).control_errors.mean()
                           - build(r, False).control_errors.mean())
        except EmptySliceError:  # no fault-free counterpart to compare with
            effect = 0.0
        (passed if effect >= MATERIAL_EFFECT else failed).append(r)
        if len(passed) == worlds:
            break
    return passed + failed


# Smallest slice-error increase that counts as causing a failure, in error-rate points.
MATERIAL_EFFECT = 0.05


def simulate_cause(data: SiteData, where: Slice, learner: Learner, cause: Cause, *, worlds: int,
                   candidates: int, seed: int, nuisance: NuisancePrior) -> FloatArray:
    """Outcome draws of shape ``(world, outcome)`` for one cause."""
    models = LabelModels(data, where, learner)
    target = np.array(list(Workbench(_ReadOnlySite(data), where, learner, seed)
                           .observe().values()))
    stream = int.from_bytes(hashlib.sha256(str(cause).encode()).digest()[:4], "big")

    def build(r: int, installed: bool = True) -> Workbench:
        twin = TwinSite(models, cause, np.random.default_rng([seed, stream, r]), nuisance,
                        installed=installed)
        return Workbench(twin, where, learner, seed * 1000 + r)

    selecting = candidates > worlds
    scored = [(_distance(build, r, target) if selecting else 0.0, r) for r in range(candidates)]
    ranked = [r for d, r in sorted(scored) if np.isfinite(d)]
    if len(ranked) < worlds:
        raise EmptySliceError(
            f"only {len(ranked)} of {candidates} twins under {cause} keep the slice")
    if selecting and cause is not Mechanism.INTRINSIC:
        ranked = _causal_first(ranked, worlds, build)
    return np.stack([outcome_vector(build(r)) for r in ranked[:worlds]])


class _ReadOnlySite:
    """Site that can be read but not measured. Guarantees that twins buy nothing."""

    def __init__(self, data: SiteData) -> None:
        self.data = data

    def audit_training_labels(self, rows: IntArray) -> IntArray:
        raise PermissionError("simulation must not buy measurements")

    def remeasure_deployment(self, rows: IntArray) -> FloatArray:
        raise PermissionError("simulation must not buy measurements")

    def acquire_training(self, where: Slice, n: int) -> tuple[FloatArray, IntArray]:
        raise PermissionError("simulation must not buy measurements")


def simulate_outcomes(site: Site, where: Slice, learner: Learner, *, worlds: int, seed: int,
                      candidates: int | None = None, nuisance: NuisancePrior | None = None,
                      mechanisms: Sequence[Cause] = MODELLED, workers: int = 1,
                      progress: Callable[[int, int], None] | None = None) -> FloatArray:
    """Outcome draws of shape ``(cause, world, outcome)``. Reads only ``site.data``.

    ``candidates`` worlds are drawn per cause (default ``4 * worlds``) and the ``worlds`` that
    best match the observed failure *and* pass the but-for test are kept. If too few pass, the
    best-matching failures of that test fill the gap, so a cause that cannot produce such a
    failure is represented by its closest attempts. ``candidates == worlds`` disables selection.
    Results do not depend on ``workers``.
    """
    candidates = 4 * worlds if candidates is None else candidates
    if candidates < worlds:
        raise ValueError("candidates must be at least worlds")
    run = partial(simulate_cause, site.data, where, learner, worlds=worlds,
                  candidates=candidates, seed=seed, nuisance=nuisance or NuisancePrior())
    out: list[FloatArray] = []
    if workers <= 1:
        for k, cause in enumerate(mechanisms):
            out.append(run(cause))
            if progress:
                progress(k + 1, len(mechanisms))
        return np.stack(out)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(run, cause)
                for cause in mechanisms]
        for k, job in enumerate(jobs):
            out.append(job.result())
            if progress:
                progress(k + 1, len(mechanisms))
    return np.stack(out)


def compound_candidates(ranking: Sequence[Mechanism]) -> tuple[Compound, ...]:
    """Pairs worth simulating when no single cause fits: the best partial explanation plus each
    other mechanism. ``ranking`` lists single mechanisms, best first."""
    usable = [m for m in ranking if m not in (Mechanism.INTRINSIC, Mechanism.UNMODELLED)]
    if len(usable) < 2:
        return ()
    return tuple(sorted(Compound.of(usable[0], other) for other in usable[1:]))
