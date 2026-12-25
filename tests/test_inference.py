"""Hypothesis updating and information gain checked against independent computations."""

import numpy as np
import pytest
from scipy.stats import multivariate_t

from empirica.hypotheses import Mechanism
from empirica.inference import EvidenceConfig, EvidenceModel, _StudentT
from empirica.twin import OUTCOMES

FULL = EvidenceConfig(observation_weight=1.0)


def test_density_matches_scipy():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4, 4))
    scale, mean, x = a @ a.T + np.eye(4), rng.normal(size=4), rng.normal(size=(7, 4))
    np.testing.assert_allclose(_StudentT.of(mean, scale, 5.0).logpdf(x),
                               multivariate_t(mean, scale, df=5).logpdf(x))


def test_posterior_is_normalised_and_starts_at_the_prior(toy_simulations):
    m = EvidenceModel(toy_simulations, OUTCOMES)
    p = np.exp(m.log_posterior({}))
    assert p.sum() == pytest.approx(1)
    assert p[-1] == pytest.approx(m.config.unmodelled_prior)


def test_update_does_not_depend_on_order(toy_simulations):
    m = EvidenceModel(toy_simulations, OUTCOMES)
    seen = {"obs_deploy_error": 0.02, "audit_labels": 0.7, "remeasure": 0.05, "refit_deploy": 0.1}
    np.testing.assert_allclose(m.log_posterior(seen),
                               m.log_posterior(dict(reversed(seen.items()))), atol=1e-9)


def test_conditional_times_marginal_equals_joint(toy_simulations):
    m = EvidenceModel(toy_simulations, OUTCOMES, FULL)
    a, b = {"refit_deploy": 0.3}, {"audit_labels": 0.2}
    cols, old = m._columns(tuple(b)), m._columns(tuple(a))
    for h in range(len(m.mean)):
        mu, scale, nu = m._conditional(h, cols, old, np.array(list(a.values())))
        step = _StudentT.of(mu, scale, nu).logpdf(np.array([[0.2]]))[0]
        assert m._loglik(a)[h] + step == pytest.approx(m._loglik({**a, **b})[h])


def test_decisive_outcome_identifies_the_mechanism(toy_simulations):
    m = EvidenceModel(toy_simulations, OUTCOMES)
    p = np.exp(m.log_posterior({"audit_labels": 0.8}))
    assert m.mechanisms[int(p.argmax())] is Mechanism.LABEL and p.max() > 0.9


def test_outcome_no_hypothesis_predicts_goes_to_none_of_the_above(toy_simulations):
    m = EvidenceModel(toy_simulations, OUTCOMES)
    odd = {"audit_labels": 0.8, "remeasure": 0.8, "acquire_train": 0.8, "raise_capacity": 0.8}
    p = np.exp(m.log_posterior(odd))
    assert m.mechanisms[int(p.argmax())] is Mechanism.UNMODELLED


def test_observation_weight_discounts_passive_evidence_only(toy_simulations):
    sims = toy_simulations.copy()
    sims[1, :, 0] += 0.5
    obs, exp = {"obs_deploy_error": 0.5}, {"audit_labels": 0.8}
    weak, strong = (EvidenceModel(sims, OUTCOMES, EvidenceConfig(observation_weight=w))
                    for w in (0.0, 1.0))
    np.testing.assert_allclose(weak.log_posterior(obs), weak.log_prior)
    assert strong.log_posterior(obs)[1] > strong.log_prior[1] + 0.5
    np.testing.assert_allclose(weak.log_posterior(exp), strong.log_posterior(exp))


def test_correlated_evidence_is_not_counted_twice():
    rng = np.random.default_rng(0)
    sims = rng.normal(0, 0.05, (7, 200, len(OUTCOMES)))
    i, k = OUTCOMES.index("refit_deploy"), OUTCOMES.index("prune_suspect")
    sims[:, :, k] = sims[:, :, i] + rng.normal(0, 0.005, (7, 200))
    sims[5, :, [i, k]] += 0.1
    cfg = {"correlation_shrinkage": 0.02, "discrepancy_sd": 0.001}
    joint, naive = (EvidenceModel(sims, OUTCOMES, EvidenceConfig(independent=b, **cfg))
                    for b in (False, True))
    one, two = {"refit_deploy": 0.1}, {"refit_deploy": 0.1, "prune_suspect": 0.1}

    def odds(m, seen):
        lp = m.log_posterior(seen)
        return lp[5] - lp[0]

    extra_joint, extra_naive = (odds(m, two) - odds(m, one) for m in (joint, naive))
    assert extra_naive > 3 * abs(extra_joint)


def test_information_gain_matches_numerical_integration():
    """Two equiprobable mechanisms, one outcome: compare Monte Carlo with quadrature."""
    rng = np.random.default_rng(0)
    sims = rng.normal(0, 0.1, (2, 4000, len(OUTCOMES)))
    j = OUTCOMES.index("refit_deploy")
    sims[1, :, j] += 0.15
    m = EvidenceModel(sims, OUTCOMES, EvidenceConfig(unmodelled_prior=1e-12, dof=50),
                      (Mechanism.INTRINSIC, Mechanism.LABEL))
    grid = np.linspace(-2, 2, 40001)
    p = np.stack([np.exp(_StudentT.of(m.mean[h][[j]], m.scale[h][np.ix_([j], [j])], 50)
                         .logpdf(grid[:, None])) for h in range(2)])
    mix = p.mean(axis=0)
    exact = np.trapezoid(0.5 * (p * np.log2(p / mix)).sum(axis=0), grid)
    assert m.information_gain(("refit_deploy",), {}, draws=4000) == pytest.approx(exact, abs=0.02)


def test_information_gain_properties(toy_simulations):
    m = EvidenceModel(toy_simulations, OUTCOMES)
    audit, placebo, both, none = m.gain_table(
        [("audit_labels",), ("bootstrap_refit",), ("audit_labels", "remeasure"), ()], {},
        draws=2000)
    # The placebo is not worth exactly zero: a wild value would point to 'none of the above'.
    assert audit > 0.4 and placebo < audit / 5 and both > audit and none == 0.0


def test_prior_weights_shift_belief_and_are_validated(toy_simulations):
    weights = np.ones(7)
    weights[1] = 5
    p = np.exp(EvidenceModel(toy_simulations, OUTCOMES, prior=weights).log_posterior({}))
    assert p[1] == pytest.approx(5 * p[0]) and p.sum() == pytest.approx(1)
    with pytest.raises(ValueError, match="positive weight"):
        EvidenceModel(toy_simulations, OUTCOMES, prior=np.zeros(7))


def test_bad_simulation_shapes_are_rejected():
    with pytest.raises(ValueError):
        EvidenceModel(np.zeros((7, 10, 3)), OUTCOMES)
    with pytest.raises(ValueError):
        EvidenceModel(np.zeros((7, 2, len(OUTCOMES))), OUTCOMES)


def test_calibration_when_the_model_is_correct():
    """Posterior probabilities must match hit rates when outcomes come from the model itself."""
    rng = np.random.default_rng(5)
    means = rng.normal(0, 0.12, (7, len(OUTCOMES)))
    sims = means[:, None] + rng.normal(0, 0.1, (7, 400, len(OUTCOMES)))
    m = EvidenceModel(sims, OUTCOMES, EvidenceConfig(
        unmodelled_prior=1e-9, dof=100, discrepancy_sd=0.0, observation_weight=1.0))
    conf, hit = [], []
    for _ in range(3000):
        h = rng.integers(7)
        x = means[h] + rng.normal(0, 0.1, len(OUTCOMES))
        p = np.exp(m.log_posterior(dict(zip(OUTCOMES[3:7], x[3:7], strict=True))))
        conf.append(p.max())
        hit.append(p.argmax() == h)
    assert np.mean(conf) == pytest.approx(np.mean(hit), abs=0.04)
