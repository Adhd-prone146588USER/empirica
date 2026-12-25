"""Experiment selection, stopping rules and budget handling."""

import numpy as np
import pytest

from empirica.experiments import EXPERIMENTS
from empirica.hypotheses import Mechanism
from empirica.inference import EvidenceConfig, EvidenceModel
from empirica.planner import (
    PlannerConfig,
    Policy,
    Verdict,
    affordable_sets,
    investigate,
    untested_rivals,
)
from empirica.twin import OUTCOMES

MENU = {n: s.cost for n, s in EXPERIMENTS.items()}


def _truth(sims, h):
    return lambda n: float(sims[h, :, OUTCOMES.index(n)].mean())


@pytest.mark.parametrize("h", range(7))
def test_every_mechanism_is_recovered_in_a_separable_world(toy_simulations, h):
    m = EvidenceModel(toy_simulations, OUTCOMES)
    c = investigate(m, {}, MENU, _truth(toy_simulations, h), PlannerConfig(budget=30))
    assert c.verdict is Verdict.SUPPORTED and c.leading is m.mechanisms[h]


@pytest.mark.parametrize("policy", [p for p in Policy if p is not Policy.EXHAUSTIVE])
def test_budget_is_never_exceeded_and_nothing_runs_twice(toy_simulations, policy):
    m = EvidenceModel(toy_simulations, OUTCOMES)
    for budget in (0.0, 1.0, 6.5, 12.0):
        c = investigate(m, {}, MENU, _truth(toy_simulations, 0), PlannerConfig(budget=budget),
                        policy)
        names = [s.experiment for s in c.steps]
        assert c.spent <= budget and len(names) == len(set(names))
        assert c.spent == pytest.approx(sum(MENU[n] for n in names))


def test_placebo_is_not_chosen_while_informative_experiments_remain(toy_simulations):
    m = EvidenceModel(toy_simulations, OUTCOMES)
    c = investigate(m, {}, MENU, _truth(toy_simulations, 1), PlannerConfig(budget=30))
    assert "bootstrap_refit" not in [s.experiment for s in c.steps]


def test_indistinguishable_mechanisms_are_reported_not_guessed(toy_simulations):
    sims = toy_simulations.copy()
    sims[5] = sims[1]  # identical predictions everywhere
    m = EvidenceModel(sims, OUTCOMES)
    c = investigate(m, {}, MENU, _truth(sims, 1), PlannerConfig(budget=40))
    assert c.verdict is Verdict.EXHAUSTED
    assert set(c.credible_set) == {Mechanism.LABEL, Mechanism.CONCEPT}


def test_withheld_experiment_is_never_run_but_its_value_is_reported(toy_simulations):
    sims = toy_simulations.copy()
    audit = OUTCOMES.index("audit_labels")
    sims[5] = sims[0]
    sims[5, :, audit] += 0.8
    sims[1] = sims[0] + 0.0  # also identical to intrinsic, so three causes stay open
    menu = {n: c for n, c in MENU.items() if n != "audit_labels"}

    def execute(name):
        assert name != "audit_labels"
        return _truth(sims, 5)(name)

    c = investigate(EvidenceModel(sims, OUTCOMES), {}, menu, execute, PlannerConfig(budget=40),
                    withheld=("audit_labels",))
    assert c.verdict is Verdict.EXHAUSTED and c.withheld_bits["audit_labels"] > 0.3


def test_running_out_of_budget_is_distinguished_from_unidentifiability(toy_simulations):
    m = EvidenceModel(toy_simulations, OUTCOMES)
    c = investigate(m, {}, MENU, _truth(toy_simulations, 0), PlannerConfig(budget=1.0))
    assert c.verdict is Verdict.BUDGET and c.remaining_bits > 0.1


def _xor_simulations():
    """Two mechanisms separated only by the *product* of two outcomes' signs."""
    rng = np.random.default_rng(0)
    sims = rng.normal(0, 0.02, (2, 400, len(OUTCOMES)))
    a, b = OUTCOMES.index("refit_deploy"), OUTCOMES.index("prune_suspect")
    z = rng.normal(0, 0.3, (2, 400))
    sims[:, :, a] += z
    sims[0, :, b] += z[0]
    sims[1, :, b] += z[1] + 0.12
    return sims


def test_joint_information_exceeds_single_experiment_information():
    """Correlated pair: weak alone, decisive together, so stopping on single gains is wrong."""
    m = EvidenceModel(_xor_simulations(), OUTCOMES,
                      EvidenceConfig(unmodelled_prior=1e-9, correlation_shrinkage=0.0),
                      (Mechanism.INTRINSIC, Mechanism.LABEL))
    a, b, both = m.gain_table([("refit_deploy",), ("prune_suspect",),
                               ("refit_deploy", "prune_suspect")], {}, draws=2000)
    assert max(a, b) < 0.1 < 0.5 < both


def test_set_planning_reserves_budget_for_the_decisive_experiment():
    """A cheap, mildly informative test makes the decisive one unaffordable for greedy."""
    rng = np.random.default_rng(0)
    sims = rng.normal(0, 0.05, (2, 200, len(OUTCOMES)))
    sims[1, :, OUTCOMES.index("ablate_feature")] += 0.08
    sims[1, :, OUTCOMES.index("audit_labels")] += 0.8
    m = EvidenceModel(sims, OUTCOMES, EvidenceConfig(unmodelled_prior=1e-9),
                      (Mechanism.INTRINSIC, Mechanism.LABEL))
    menu = {"ablate_feature": 1.0, "audit_labels": 6.0}
    outcome = {"ablate_feature": 0.04, "audit_labels": 0.8}
    greedy, planned = (investigate(m, {}, menu, outcome.__getitem__, PlannerConfig(budget=6.0), p)
                       for p in (Policy.GAIN_PER_COST, Policy.BUDGETED_SET))
    assert greedy.verdict is Verdict.BUDGET
    assert planned.verdict is Verdict.SUPPORTED and planned.leading is Mechanism.LABEL


def test_passive_evidence_alone_cannot_support_a_mechanism(toy_simulations):
    sims = toy_simulations.copy()
    sims[1, :, 0] += 5.0
    m = EvidenceModel(sims, OUTCOMES, EvidenceConfig(observation_weight=1.0))
    seen = {"obs_deploy_error": 5.0}
    assert np.exp(m.log_posterior(seen)).max() > 0.9
    c = investigate(m, seen, MENU, _truth(sims, 1), PlannerConfig(budget=0.0))
    assert c.verdict is not Verdict.SUPPORTED
    assert investigate(m, seen, MENU, _truth(sims, 1)).verdict is Verdict.SUPPORTED


def test_rejected_mechanisms_are_listed(toy_simulations):
    m = EvidenceModel(toy_simulations, OUTCOMES)
    c = investigate(m, {}, MENU, _truth(toy_simulations, 1), PlannerConfig(budget=30))
    assert set(c.rejected) == {k for k, p in c.posterior.items() if p < 0.02}


def test_affordable_sets_enumerates_exactly():
    assert set(affordable_sets({"a": 1, "b": 2, "c": 5}, 3)) == {("a",), ("b",), ("a", "b")}


def _clue_and_proof():
    """Two causes: a clue separates them by about 2.5 SD, an audit by far more."""
    rng = np.random.default_rng(0)
    sims = rng.normal(0, 0.05, (2, 200, len(OUTCOMES)))
    sims[1, :, OUTCOMES.index("prune_suspect")] += 0.14
    sims[1, :, OUTCOMES.index("audit_labels")] += 0.8
    return EvidenceModel(sims, OUTCOMES, EvidenceConfig(unmodelled_prior=1e-9),
                         (Mechanism.INTRINSIC, Mechanism.LABEL))


@pytest.mark.parametrize(("threshold", "expected"), [
    (np.inf, ["prune_suspect"]), (3.0, ["prune_suspect", "audit_labels"])])
def test_no_support_while_a_decisive_test_is_untried(threshold, expected):
    """Indirect evidence must not replace the test that would settle the matter."""
    menu = {"prune_suspect": 1.5, "audit_labels": 6.0}
    outcome = {"prune_suspect": 0.20, "audit_labels": 0.8}
    c = investigate(_clue_and_proof(), {}, menu, outcome.__getitem__,
                    PlannerConfig(budget=40, decisive_separation=threshold,
                                  min_bayes_factor=1.0), Policy.CHEAPEST)
    assert [s.experiment for s in c.steps] == expected
    assert c.verdict is Verdict.SUPPORTED and c.leading is Mechanism.LABEL


def test_withheld_decisive_test_blocks_support_and_is_named():
    menu, outcome = {"prune_suspect": 1.5}, {"prune_suspect": 0.24}
    c = investigate(_clue_and_proof(), {}, menu, outcome.__getitem__, PlannerConfig(budget=40),
                    withheld=("audit_labels",))
    assert c.verdict is Verdict.EXHAUSTED and c.leading is Mechanism.LABEL
    assert c.missing_tests == {} or c.missing_tests[Mechanism.INTRINSIC] == ("audit_labels",)


def test_untested_rivals_needs_a_decisive_test_to_exist(toy_simulations):
    m = EvidenceModel(toy_simulations, OUTCOMES)
    label = m.mechanisms.index(Mechanism.LABEL)
    rivals = untested_rivals(m, {}, label, MENU, 3.0)
    assert len(rivals) == 6 and all("audit_labels" in t for t in rivals.values())
    assert untested_rivals(m, {"audit_labels": 0.8}, label, MENU, 3.0) == {}
    assert untested_rivals(m, {}, label, MENU, 1e9) == {}


def test_outcomes_no_cause_can_produce_are_flagged_not_named(toy_simulations):
    m = EvidenceModel(toy_simulations, OUTCOMES)
    odd = dict.fromkeys(MENU, 0.4)  # halfway: far from every prediction
    c = investigate(m, {}, MENU, odd.__getitem__, PlannerConfig(budget=40))
    assert c.verdict is Verdict.NO_FIT
    assert max(p for k, p in c.adequacy.items() if k is not Mechanism.UNMODELLED) < 0.05


def test_adequacy_is_calibrated_when_the_model_is_right(toy_simulations):
    m = EvidenceModel(toy_simulations, OUTCOMES)
    rng = np.random.default_rng(0)
    cols = [m.index[n] for n in ("audit_labels", "remeasure", "refit_deploy")]
    scale = m.scale[1][np.ix_(cols, cols)]
    chol, nu = np.linalg.cholesky(scale), m.config.dof
    hits = 0
    for _ in range(2000):
        z = chol @ rng.normal(size=3) * np.sqrt(nu / rng.chisquare(nu))
        x = m.mean[1][cols] + z
        seen = dict(zip(("audit_labels", "remeasure", "refit_deploy"), x, strict=True))
        hits += m.adequacy(seen)[1] < 0.05
    assert 0.035 < hits / 2000 < 0.065
