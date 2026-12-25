"""Independently designed population and faults, sharing only the interface of ``generator``.

Written without sight of the simulated twins or the inference code, to test generalisation.

Population: three customer segments (a latent Gaussian mixture) drive correlated blocks of 6-12
features with mixed marginals: skewed amounts, bounded percentages, ages, counts, ordinal grades
and a status code or saturating score that acts as the proxy. Outside the slice the label follows
a random shallow tree or a radial bump; inside, a stepped cut-off on one key feature. The slice
has one or two conditions.

Every fault acts on the row, not on a logit: annotators mostly miss one class, cut-offs move,
features are filled with defaults or misread units, and under-representation tapers with depth.
Two pairs are observationally identical by construction, down to the random draws. A systematic
annotator applies the cut-off that the concept change retires, and a decoupled feature really
takes the values that a broken pipeline would have written. Only an audit or a re-measurement
separates them.
"""

from __future__ import annotations

import numpy as np

from empirica.benchmark.generator import SCENARIOS, Fault, Scenario, _Labelled
from empirica.types import BoolArray, Condition, FloatArray, IntArray, Slice

SUPPORTED: frozenset[Fault] = frozenset(Fault) - {Fault.DEPLOY_LABEL_ERROR}

INDEPENDENT_SCENARIOS: tuple[Scenario, ...] = tuple(
    s for s in SCENARIOS if SUPPORTED.issuperset(s.faults))

_CONTINUOUS = ("amount", "percent", "age", "two_tier")
_ANY = (*_CONTINUOUS, "count", "grade")
_FILLS = ("default", "mean", "carry_forward", "cap", "unit")
_N_CODES = 5


def _marginal(kind: str, z: FloatArray) -> FloatArray:
    """Turn a latent score into a recorded-looking, non-negative column."""
    out: FloatArray
    if kind == "amount":
        out = np.asarray(20.0 * np.exp(0.55 * z))
    elif kind == "percent":
        out = np.asarray(100.0 / (1.0 + np.exp(-1.2 * z)))
    elif kind == "age":
        out = np.clip(np.round(46.0 + 14.0 * z), 18.0, 95.0)
    elif kind == "two_tier":
        out = np.asarray(np.maximum(30.0 + 5.0 * z + 14.0 * (z > 0.2), 0.0))
    elif kind == "count":
        out = np.floor(np.exp(1.7 + 0.6 * z))
    else:
        out = np.asarray(1.0 + np.digitize(z, [-1.0, -0.2, 0.5, 1.3]), dtype=np.float64)
    return np.asarray(out, dtype=np.float64)


def _rank(reference: FloatArray, values: FloatArray) -> FloatArray:
    """Mid-rank of ``values`` within a sorted reference sample, in [0, 1]."""
    low = np.searchsorted(reference, values, side="left")
    high = np.searchsorted(reference, values, side="right")
    return np.asarray((low + high) / (2.0 * len(reference)))


class EmptyRegionError(ValueError):
    """Clean data cannot fall in this region; it exists only because of the fault."""


class IndependentWorld:
    """Hidden population with the same interface as ``generator.World``."""

    def __init__(self, scenario: Scenario, seed: int) -> None:
        if not SUPPORTED.issuperset(scenario.faults):
            raise ValueError(f"unsupported scenario {scenario.name!r}")
        self.faults = frozenset(scenario.faults)
        # The population depends on the seed only, so scenarios are comparable at equal seeds.
        rng = np.random.default_rng([seed, 7301])
        self.n_features = int(rng.integers(6, 13))
        roles = [int(j) for j in rng.permutation(self.n_features)]
        self.a, self.b, self.key, self.side, self.other, self.proxy = roles[:6]
        self._make_covariates(rng)
        reference = self.covariates(rng, 30_000)
        self.reference = np.sort(reference, axis=0)
        self.where = self._make_slice(rng, reference)
        local = reference[self.where.mask(reference)]
        self.local_key = np.sort(local[:, self.key])
        self.local_side = np.sort(local[:, self.side])
        self._make_rules(rng, [j for j in roles[3:] if j != self.proxy])
        self._make_faults(rng, reference)

    # -- population ---------------------------------------------------------------------------

    def _make_covariates(self, rng: np.random.Generator) -> None:
        d = self.n_features
        self.kinds = [str(k) for k in rng.choice(_ANY, d)]
        for j in (self.a, self.b, self.key, self.side):
            self.kinds[j] = str(rng.choice(_CONTINUOUS))
        self.segment_share = rng.dirichlet([6.0, 4.0, 3.0])
        self.segment_mean = rng.normal(0.0, 0.45, (3, d))
        self.block = rng.integers(0, 3, d)
        self.loading = rng.uniform(0.2, 0.65, d) * rng.choice([-1.0, 1.0], d)
        self.saturating = bool(rng.random() < 0.5)
        self.code_share = rng.dirichlet(np.full(_N_CODES, 5.0))
        self.code_of = rng.permutation(_N_CODES)[:2]

    def covariates(self, rng: np.random.Generator, n: int) -> FloatArray:
        """Draw rows. The proxy column is a placeholder until the label is known."""
        segment = rng.choice(3, n, p=self.segment_share)
        factor = rng.normal(size=(n, 3))[:, self.block]
        own = rng.normal(size=(n, self.n_features))
        z = self.segment_mean[segment] + self.loading * factor + np.sqrt(
            1.0 - self.loading**2) * own
        x = np.column_stack([_marginal(k, z[:, j]) for j, k in enumerate(self.kinds)])
        x[:, self.proxy] = 0.0
        return np.asarray(x)

    def _make_slice(self, rng: np.random.Generator, x: FloatArray) -> Slice:
        target = float(rng.uniform(0.14, 0.20))
        features = (self.a,) if rng.random() < 0.4 else (self.a, self.b)
        ops = [str(op) for op in rng.choice([">", "<="], 2)]

        def at(q: float) -> Slice:
            return Slice(tuple(
                Condition(j, op, float(np.quantile(x[:, j], 1.0 - q if op == ">" else q)))
                for j, op in zip(features, ops, strict=False)))

        low, high = 0.0, 1.0
        for _ in range(25):
            q = (low + high) / 2.0
            low, high = (low, q) if at(q).mask(x).mean() > target else (q, high)
        return at(low)

    def _depth(self, x: FloatArray) -> FloatArray:
        """Rank distance to the slice boundary: 0 at the edge, 1 at the core, negative outside."""
        depth = np.full(len(x), np.inf)
        for c in self.where.conditions:
            reference = self.reference[:, c.feature]
            edge = float(np.searchsorted(reference, c.threshold, side="right") / len(reference))
            rank = _rank(reference, x[:, c.feature])
            margin = (rank - edge) / (1.0 - edge) if c.op == ">" else (edge - rank) / edge
            depth = np.minimum(depth, margin)
        return depth

    # -- label rules --------------------------------------------------------------------------

    def _make_rules(self, rng: np.random.Generator, pool: list[int]) -> None:
        self.tree_feature = rng.choice(pool, 7)
        self.tree_feature[0], self.tree_feature[1:3] = self.side, self.other
        self.tree_cut = rng.uniform(0.3, 0.7, 7)
        first = rng.integers(0, 2, 4)
        self.tree_leaf = np.column_stack([first, 1 - first]).ravel()
        self.use_bump = bool(rng.random() < 0.4)
        self.bump_centre = rng.uniform(0.35, 0.65, 2)
        self.bump_radius = float(rng.uniform(0.33, 0.42))
        self.noise = float(rng.uniform(0.03, 0.07))
        self.upward = bool(rng.random() < 0.5)
        self.step = float(rng.uniform(0.08, 0.16) * rng.choice([-1.0, 1.0]))
        cuts = [float(rng.uniform(0.27, 0.35)), float(rng.uniform(0.65, 0.73))]
        if rng.random() < 0.5:
            cuts.reverse()
        self.cut, self.retired_cut = cuts
        # In the other variant a whole side segment is reassigned to one class instead.
        self.reassign = bool(rng.random() < 0.4)
        self.reassigned_share = float(rng.uniform(0.7, 0.8))
        self.grid = int(rng.integers(3, 5))

    def _outside_rule(self, x: FloatArray) -> IntArray:
        if self.use_bump:
            u = _rank(self.reference[:, self.side], x[:, self.side]) - self.bump_centre[0]
            v = _rank(self.reference[:, self.other], x[:, self.other]) - self.bump_centre[1]
            return np.asarray(u**2 + v**2 < self.bump_radius**2, dtype=np.int64)
        ranks = np.column_stack([_rank(self.reference[:, j], x[:, j])
                                 for j in range(self.n_features)])
        node = np.zeros(len(x), dtype=np.int64)
        for _ in range(3):
            right = ranks[np.arange(len(x)), self.tree_feature[node]] > self.tree_cut[node]
            node = 2 * node + 1 + right
        return np.asarray(self.tree_leaf[node - 7], dtype=np.int64)

    def _inside_rule(self, x: FloatArray, retired: bool) -> IntArray:
        u = _rank(self.local_key, x[:, self.key])
        v = _rank(self.local_side, x[:, self.side])
        if Fault.UNDERFIT in self.faults:
            cells = np.floor(u * self.grid * 0.9999) + np.floor(v * self.grid * 0.9999)
            return np.asarray(cells % 2, dtype=np.int64)
        moved = retired and not self.reassign
        cut = (self.retired_cut if moved else self.cut) + self.step * (v > 0.5)
        positive = (u > cut) == self.upward
        if retired and self.reassign:
            # The minority class of the current rule absorbs most of the segment.
            minority = (self.cut < 0.5) != self.upward
            positive = np.where(v < self.reassigned_share, minority, positive)
        return np.asarray(positive, dtype=np.int64)

    def _probability(self, x: FloatArray, inside: BoolArray, retired: bool) -> FloatArray:
        label = np.where(inside, self._inside_rule(x, retired), self._outside_rule(x))
        p = np.where(label == 1, 1.0 - self.noise, self.noise)
        if Fault.INTRINSIC in self.faults:
            # An unrecorded factor decides most outcomes in the slice.
            p = np.where(inside, self.hidden_share * self.hidden_rate
                         + (1.0 - self.hidden_share) * p, p)
        return np.asarray(p)

    # -- faults -------------------------------------------------------------------------------

    def _make_faults(self, rng: np.random.Generator, reference: FloatArray) -> None:
        self.hidden_share = float(rng.uniform(0.6, 0.85))
        self.hidden_rate = float(rng.uniform(0.42, 0.58))
        self.kept = float(rng.uniform(0.75, 1.0))
        self.kept_core = float(rng.uniform(0.0, 0.02))
        self.kept_edge = float(rng.uniform(0.15, 0.35))
        # Annotators under-report the commoner class of the slice.
        self.missed_class = int((self.cut < 0.5) == self.upward)
        self.miss_easy = float(rng.uniform(0.1, 0.25))
        self.miss_hard = float(rng.uniform(0.7, 0.85))
        self.false_alarm = float(rng.uniform(0.02, 0.10))
        self.reach = float(rng.uniform(0.92, 0.99))
        self.leak = float(rng.uniform(0.1, 0.3))
        self.fill = str(rng.choice(_FILLS))
        self.fill_mean = float(np.round(reference[:, self.key].mean(), 1))
        self.cap = float(np.quantile(self.local_key, rng.uniform(0.08, 0.2)))
        self.unit = float(rng.choice([1.0 / 2.54, 2.205]))
        self.outage = int(rng.integers(8, 30))
        self.code_reliability = float(rng.uniform(0.85, 0.97))
        self.score_gain = float(rng.uniform(0.9, 1.6))
        self.label_error = float(rng.uniform(0.01, 0.04))
        self.stale = float(rng.uniform(0.0, 0.04))
        self.annotator_error = float(rng.uniform(0.01, 0.04))

    def _touched(self, rng: np.random.Generator, x: FloatArray, inside: BoolArray) -> BoolArray:
        """Almost all of the slice, plus some rows in a thin band just across its boundary."""
        band = ~inside & (self._depth(x) > -0.05)
        u = rng.random(len(x))
        return np.asarray((inside & (u < self.reach)) | (band & (u < self.leak)))

    def _corrupt(self, column: FloatArray) -> FloatArray:
        """What the broken pipeline writes in place of the key feature."""
        if self.fill == "default":
            return np.zeros_like(column)
        if self.fill == "mean":
            return np.full_like(column, self.fill_mean)
        if self.fill == "cap":
            return np.minimum(column, self.cap)
        if self.fill == "unit":
            return column * self.unit
        last_good = np.arange(len(column)) // self.outage * self.outage
        return np.asarray(column[last_good])

    def _proxy_values(self, rng: np.random.Generator, y: IntArray,
                      touched: BoolArray, training: bool) -> FloatArray:
        """A status code or score: weakly tied to the outcome, or written after it."""
        n = len(y)
        follows, idle = rng.random(n), rng.choice(_N_CODES, n, p=self.code_share)
        coin, jitter = rng.integers(0, 2, n), rng.normal(size=n)
        active = touched if Fault.SHORTCUT in self.faults else np.zeros(n, dtype=bool)
        # At deployment the field keeps its distribution but no longer reflects the outcome.
        source = y if training else np.where(active, coin, y)
        if self.saturating:
            gain = np.where(active, self.score_gain, 0.12)
            return np.asarray(np.round(50.0 + 50.0 * np.tanh(
                gain * (2 * source - 1) + 0.8 * jitter), 1))
        linked = follows < np.where(active, self.code_reliability, 0.08)
        return np.where(linked, self.code_of[source], idle).astype(np.float64)

    # -- sampling -----------------------------------------------------------------------------

    def _rows(self, rng: np.random.Generator, n: int, training: bool,
              only: Slice | None) -> FloatArray:
        if only is not None:
            pool: list[FloatArray] = []
            found = 0
            for _ in range(2_000):
                x = self.covariates(rng, 10_000)
                pool.append(x[only.mask(x)])
                found += len(pool[-1])
                if found >= n:
                    return np.asarray(np.vstack(pool)[:n])
            raise EmptyRegionError("the requested slice is almost empty in this population")
        if not training:
            return self.covariates(rng, n)
        x = self.covariates(rng, 2 * n)
        keep = np.full(len(x), self.kept)
        if Fault.COVARIATE in self.faults:
            taper = np.exp(-np.maximum(self._depth(x), 0.0) / 0.08)
            keep = self.kept_core + (self.kept_edge - self.kept_core) * taper
        return np.asarray(x[~self.where.mask(x) | (rng.random(len(x)) < keep)][:n])

    def sample(self, rng: np.random.Generator, n: int, *, training: bool,
               only: Slice | None = None, clean: bool = False) -> _Labelled:
        """Draw ``n`` rows from the training or the deployment process.

        ``clean`` changes nothing: no fault here ever touches recorded deployment labels.
        """
        x = self._rows(rng, n, training, only)
        inside = self.where.mask(x)
        touched = self._touched(rng, x, inside)
        u = rng.random(n)
        y_now = (u < self._probability(x, inside, retired=False)).astype(np.int64)
        y_seen = y_now
        if training and self.faults & {Fault.LABEL_SYSTEMATIC, Fault.CONCEPT_REVERSE}:
            old = (u < self._probability(x, inside, retired=True)).astype(np.int64)
            y_seen = np.where(touched, old, y_now)
        # Same recorded data; the faults differ only in whether the old rule was ever correct.
        y_true = y_now if Fault.LABEL_SYSTEMATIC in self.faults else y_seen

        x_true = x.copy()
        x_true[:, self.proxy] = self._proxy_values(rng, y_seen, touched, training)
        x_rec, y_rec = x_true.copy(), y_seen.copy()

        broken = {Fault.TRAIN_FEATURE} if training else {Fault.MISSING, Fault.CONCEPT_DECOUPLE}
        if self.faults & broken:
            x_rec[touched, self.key] = self._corrupt(x[:, self.key])[touched]
            if Fault.CONCEPT_DECOUPLE in self.faults:
                x_true = x_rec.copy()

        if training:
            if Fault.LABEL_RANDOM in self.faults:
                # Annotators overlook one class, more often as the side feature grows.
                load = _rank(self.local_side, x[:, self.side])
                miss = self.miss_easy + (self.miss_hard - self.miss_easy) * load
                rate = np.where(y_rec == self.missed_class, miss, self.false_alarm)
                hit = touched & (rng.random(n) < rate)
                y_rec[hit] = 1 - y_rec[hit]
            slip = rng.random(n) < self.label_error
            y_rec[slip] = 1 - y_rec[slip]
        else:
            for j in range(self.n_features):
                if j not in self.where.features:
                    old_row = rng.random(n) < self.stale
                    x_rec[old_row, j] = np.roll(x_rec[:, j], 1)[old_row]
        return _Labelled(x_rec, y_rec, x_true, y_true)
