"""Bayesian updating over mechanisms from simulated outcome distributions.

Outcomes from one investigation are correlated: they share a control model, a dataset and an
unknown fault severity. Multiplying per-experiment likelihoods would count shared evidence twice
and yield overconfident posteriors. Outcomes are therefore modelled *jointly* per hypothesis as a
multivariate Student-t. Its marginals and conditionals are also multivariate t, so updating on any
subset of experiments, in any order, is exact, order-independent and closed form.

Observational summaries get special treatment. Write ``o`` for them and ``e`` for experiments:

    posterior(h)  proportional to  prior(h) * p(o | h)**lam * p(e | o, h)

Passive observations are discounted by ``observation_weight`` (``lam`` in [0, 1]) because they are
where a wrong simulator does most damage and because association alone should not settle a cause.
They still enter ``p(e | o, h)`` at full strength: how big the failure is affects what each
experiment should show. ``lam = 1`` recovers ordinary Bayes.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import gammaln, logsumexp

from empirica.experiments import OBSERVATIONS
from empirica.hypotheses import MODELLED, Mechanism
from empirica.types import FloatArray


@dataclass(frozen=True)
class EvidenceConfig:
    dof: float = 6.0
    variance_prior_weight: float = 6.0
    correlation_shrinkage: float = 0.15
    discrepancy_sd: float = 0.02
    unmodelled_prior: float = 0.05
    unmodelled_inflation: float = 3.0
    observation_weight: float = 0.25
    independent: bool = False  # ablation: ignore correlation between experiments


@dataclass(frozen=True)
class _StudentT:
    """Multivariate t with a cached Cholesky factor."""

    mean: FloatArray
    chol: FloatArray
    dof: float

    @classmethod
    def of(cls, mean: FloatArray, scale: FloatArray, dof: float) -> _StudentT:
        return cls(mean, np.linalg.cholesky(scale), dof)

    def logpdf(self, x: FloatArray) -> FloatArray:
        d = len(self.mean)
        z = solve_triangular(self.chol, (x - self.mean).T, lower=True, check_finite=False)
        maha = np.einsum("ij,ij->j", z, z)
        return np.asarray(
            gammaln((self.dof + d) / 2) - gammaln(self.dof / 2)
            - 0.5 * d * np.log(self.dof * np.pi) - np.log(np.diag(self.chol)).sum()
            - 0.5 * (self.dof + d) * np.log1p(maha / self.dof))


class EvidenceModel:
    """Joint outcome model for each mechanism plus a diffuse 'none of the above'."""

    def __init__(self, simulated: FloatArray, names: tuple[str, ...],
                 config: EvidenceConfig | None = None,
                 mechanisms: tuple[Mechanism, ...] = MODELLED) -> None:
        if simulated.ndim != 3 or simulated.shape[2] != len(names):
            raise ValueError("simulated must have shape (mechanism, world, outcome)")
        if simulated.shape[1] < 4:
            raise ValueError("at least 4 simulated worlds per mechanism are required")
        self.config = cfg = config or EvidenceConfig()
        self.names = names
        self.index = {n: i for i, n in enumerate(names)}
        self.mechanisms: tuple[Mechanism, ...] = (*mechanisms, Mechanism.UNMODELLED)
        _, r, d = simulated.shape
        mean = simulated.mean(axis=1)
        resid = simulated - mean[:, None, :]
        var = resid.var(axis=1) * r / (r - 1)
        w = cfg.variance_prior_weight
        var = (r * var + w * var.mean(axis=0)) / (r + w)
        var = var * (1 + 1 / r) + cfg.discrepancy_sd**2
        z = (resid / np.sqrt(var)[:, None, :]).reshape(-1, d)
        corr = z.T @ z
        sd = np.sqrt(np.diag(corr))
        corr = corr / np.outer(sd, sd)
        shrink = 1.0 if cfg.independent else cfg.correlation_shrinkage
        corr = (1 - shrink) * corr + shrink * np.eye(d)
        scales = [corr * np.outer(np.sqrt(v), np.sqrt(v)) for v in var]
        total = simulated.reshape(-1, d).var(axis=0) + cfg.discrepancy_sd**2
        self.mean = np.vstack([mean, mean.mean(axis=0)])
        self.scale = np.stack([*scales, np.diag(total * cfg.unmodelled_inflation)])
        # Convert covariances to t scale matrices so the modelled covariance is preserved.
        self.scale *= (cfg.dof - 2) / cfg.dof
        known = (1 - cfg.unmodelled_prior) / len(mechanisms)
        self.log_prior = np.log(np.append(np.full(len(mechanisms), known), cfg.unmodelled_prior))

    def without_observational_prior(self) -> EvidenceModel:
        """The same outcome model with the observational discount set to zero."""
        other = copy(self)
        other.config = replace(self.config, observation_weight=0.0)
        return other

    def _columns(self, names: tuple[str, ...]) -> np.ndarray:
        return np.array([self.index[n] for n in names], dtype=int)

    def _loglik(self, observed: dict[str, float]) -> FloatArray:
        if not observed:
            return np.zeros(len(self.mean))
        cols = self._columns(tuple(observed))
        o = np.array(list(observed.values()))
        return np.array([
            _StudentT.of(m[cols], s[np.ix_(cols, cols)], self.config.dof).logpdf(o[None])[0]
            for m, s in zip(self.mean, self.scale, strict=True)])

    def interventional_loglik(self, observed: dict[str, float]) -> FloatArray:
        """``log p(experiments | observations, h)``: evidence from interventions alone."""
        passive = {n: v for n, v in observed.items() if n in OBSERVATIONS}
        return self._loglik(observed) - self._loglik(passive)

    def log_posterior(self, observed: dict[str, float]) -> FloatArray:
        """Normalised log posterior given outcomes on the modelling scale."""
        passive = {n: v for n, v in observed.items() if n in OBSERVATIONS}
        joint = (self.log_prior + self.config.observation_weight * self._loglik(passive)
                 + self.interventional_loglik(observed))
        return np.asarray(joint - logsumexp(joint))

    def _conditional(self, h: int, new: np.ndarray, old: np.ndarray, o: FloatArray
                     ) -> tuple[FloatArray, FloatArray, float]:
        s, nu = self.scale[h], self.config.dof
        if len(old) == 0:
            return self.mean[h][new], s[np.ix_(new, new)], nu
        a = s[np.ix_(old, old)]
        cross = s[np.ix_(new, old)]
        delta = o - self.mean[h][old]
        gain = np.linalg.solve(a, cross.T).T
        maha = float(delta @ np.linalg.solve(a, delta))
        scale = (s[np.ix_(new, new)] - gain @ cross.T) * (nu + maha) / (nu + len(old))
        return self.mean[h][new] + gain @ delta, 0.5 * (scale + scale.T), nu + len(old)

    def information_gain(self, new: tuple[str, ...], observed: dict[str, float], *,
                         draws: int = 128, seed: int = 0) -> float:
        """Mutual information in bits between mechanism and *joint* outcomes of ``new``."""
        return self.gain_table([new], observed, draws=draws, seed=seed)[0]

    def gain_table(self, sets: Sequence[tuple[str, ...]], observed: dict[str, float], *,
                   draws: int = 128, seed: int = 0) -> list[float]:
        """Mutual information in bits for each set of candidate experiments.

        Stratified Monte Carlo with antithetic draws, weighted by the current posterior.
        The same random numbers are reused for every set, so comparisons are low-noise.
        """
        union = tuple(dict.fromkeys(n for names in sets for n in names))
        if not union:
            return [0.0] * len(sets)
        post = self.log_posterior(observed)
        cols, old = self._columns(union), self._columns(tuple(observed))
        o = np.array(list(observed.values()))
        params = [self._conditional(h, cols, old, o) for h in range(len(self.mean))]
        rng = np.random.default_rng(seed)
        half = rng.normal(size=(draws // 2, len(union)))
        nu = params[0][2]
        mix = np.sqrt(nu / rng.chisquare(nu, size=draws // 2))
        base = np.vstack([half, -half]) * np.concatenate([mix, mix])[:, None]
        live = [h for h in range(len(params)) if post[h] > np.log(1e-6)]
        samples = np.vstack([params[h][0] + base @ np.linalg.cholesky(params[h][1]).T
                             for h in live])
        position = {n: i for i, n in enumerate(union)}
        weight = np.repeat(np.exp(post[live]), len(base)) / len(base)
        source = np.repeat(np.arange(len(live)), len(base))
        out = []
        for names in sets:
            if not names:
                out.append(0.0)
                continue
            c = np.array([position[n] for n in names])
            ll = np.stack([_StudentT.of(params[h][0][c], params[h][1][np.ix_(c, c)], nu)
                           .logpdf(samples[:, c]) for h in live])
            own = ll[source, np.arange(len(samples))]
            info = weight @ (own - logsumexp(ll + post[live][:, None], axis=0)) / np.log(2)
            out.append(max(float(info), 0.0))
        return out


def entropy_bits(log_p: FloatArray) -> float:
    p = np.exp(log_p)
    return float(-np.sum(p * log_p) / np.log(2))
