"""Experiments, twins, ledger, repair and the end-to-end investigation."""

import json
from dataclasses import replace

import numpy as np
import pytest

from empirica.experiments import EXPERIMENTS, EmptySliceError, Workbench
from empirica.hypotheses import HYPOTHESES, MODELLED, Effect, Mechanism
from empirica.investigation import EngineConfig, run_investigation, summarise
from empirica.learner import ConstantModel, LearnerConfig, fit
from empirica.ledger import verify_ledger
from empirica.planner import Conclusion, PlannerConfig, Verdict
from empirica.repair import (
    Decision,
    Predictor,
    RepairContext,
    baseline,
    expected_calibration_error,
    propose_repair,
    verify_repair,
)
from empirica.twin import OUTCOMES, simulate_outcomes
from empirica.types import Condition, SiteData, Slice

LEARNER = LearnerConfig()
FAST = EngineConfig(worlds=6, candidates=12, seed=1)


# --- experiments ---------------------------------------------------------------------------

def test_direct_measurements_respond_only_to_their_own_fault(small_case):
    rate = {}
    for name in ("none", "label_random", "missing"):
        env, truth = small_case(name)
        bench = Workbench(env, truth.where, LEARNER, 0)
        rate[name] = [EXPERIMENTS[e].run(bench).value for e in ("audit_labels", "remeasure")]
    assert rate["label_random"][0] > 0.2 and rate["missing"][1] > 0.5
    assert max(rate["none"]) < 0.15 and rate["label_random"][1] < 0.15
    assert rate["missing"][0] < 0.15


def test_experiments_are_deterministic(small_case):
    values = []
    for _ in range(2):
        env, truth = small_case("shortcut")
        bench = Workbench(env, truth.where, LEARNER, 0)
        values.append([EXPERIMENTS[n].run(bench).value for n in EXPERIMENTS])
    assert values[0] == values[1]


def test_outcome_does_not_depend_on_which_experiments_ran_before(small_case):
    names = list(EXPERIMENTS)
    results = []
    for order in (names, names[::-1]):
        env, truth = small_case("covariate")
        bench = Workbench(env, truth.where, LEARNER, 0)
        results.append({n: EXPERIMENTS[n].run(bench).value for n in order})
    assert results[0] == results[1]


def test_tiny_slices_are_refused(small_case):
    env, _ = small_case("none")
    with pytest.raises(ValueError, match="fewer than 20"):
        Workbench(env, Slice((Condition(0, ">", 50.0),)), LEARNER, 0)


def test_learner_handles_a_single_class():
    model = fit(LEARNER, np.zeros((5, 2)), np.ones(5, dtype=int))
    assert isinstance(model, ConstantModel) and model.predict_proba(np.zeros((1, 2)))[0, 1] == 1


# --- twins ---------------------------------------------------------------------------------

def test_twins_agree_with_documented_predictions(small_case):
    """The human-readable predictions must match what the simulator actually does."""
    env, truth = small_case("label_systematic", config=None)
    sims = simulate_outcomes(env, truth.where, LEARNER, worlds=10, candidates=40, seed=0)
    mean = dict(zip(MODELLED, sims.mean(axis=1), strict=True))
    for mechanism, h in HYPOTHESES.items():
        for name, effect in h.predictions.items():
            value = mean[mechanism][OUTCOMES.index(name)]
            others = np.median([mean[m][OUTCOMES.index(name)] for m in MODELLED])
            if name in ("audit_labels", "remeasure"):
                assert (value > 0.5) == (effect is Effect.HIGH), (mechanism, name, value)
            elif effect is Effect.IMPROVES and name != "refit_deploy":
                assert value > others + 0.01, (mechanism, name, value, others)


def test_twins_never_touch_purchased_measurements(small_case):
    env, truth = small_case("missing")
    simulate_outcomes(env, truth.where, LEARNER, worlds=4, candidates=4, seed=0)
    assert not env.usage


def test_matching_makes_twins_resemble_the_observed_failure(small_case):
    env, truth = small_case("label_systematic")
    seen = Workbench(env, truth.where, LEARNER, 0).observe()["obs_deploy_error"]
    kw = {"worlds": 6, "seed": 0, "mechanisms": (Mechanism.LABEL,)}
    plain = simulate_outcomes(env, truth.where, LEARNER, candidates=6, **kw)[0, :, 0]
    matched = simulate_outcomes(env, truth.where, LEARNER, candidates=36, **kw)[0, :, 0]
    assert abs(matched - seen).mean() < abs(plain - seen).mean()


# --- investigation and ledger ---------------------------------------------------------------

@pytest.fixture(scope="module")
def finished(small_case, tmp_path_factory):
    env, truth = small_case("missing")
    path = tmp_path_factory.mktemp("ledger") / "run.jsonl"
    return run_investigation(env, truth.where, FAST, ledger_path=path), path, env


def test_every_step_is_recorded_with_provenance(finished):
    inv, path, env = finished
    lines = [json.loads(x)["record"] for x in path.read_text().splitlines()]
    assert [r["experiment"] for r in lines] == [s.experiment for s in inv.conclusion.steps]
    assert lines, "expected at least one experiment"
    for r in lines:
        for key in ("experiment_id", "investigation_id", "intervention", "control",
                    "dataset_version", "code_version", "seed", "interpretation"):
            assert r[key] not in (None, "")
        assert set(r["hypothesis_status"].values()) <= {"supported", "rejected", "unresolved"}
        assert sum(r["posterior_after"].values()) == pytest.approx(1)
    bought = {"audit_labels", "remeasure", "acquire_train"}
    assert set(env.usage) == bought & {r["experiment"] for r in lines}


def test_ledger_detects_edits_deletions_and_truncation(finished, tmp_path):
    inv, path, _ = finished
    lines = path.read_text().splitlines()
    assert verify_ledger(path, inv.ledger.head)
    changed = json.loads(lines[0])
    changed["record"]["outcome"] = 0.123456
    (tmp_path / "edit").write_text("\n".join([json.dumps(changed), *lines[1:]]))
    assert not verify_ledger(tmp_path / "edit")
    (tmp_path / "cut").write_text("\n".join(lines[:-1]))
    assert not verify_ledger(tmp_path / "cut", inv.ledger.head)


def test_investigation_is_bitwise_reproducible(finished, small_case):
    inv, _, _ = finished
    env, truth = small_case("missing")
    again = run_investigation(env, truth.where, FAST)
    assert again.ledger.head == inv.ledger.head
    assert again.conclusion.posterior == inv.conclusion.posterior


def test_changing_only_sealed_truth_changes_nothing(finished, small_case):
    """Canary: the engine's output cannot depend on evaluator metadata."""
    env, truth = small_case("missing")
    where = truth.where
    object.__setattr__(truth, "scenario", None)
    object.__setattr__(truth, "y_final", 1 - truth.y_final)
    again = run_investigation(env, where, FAST)
    assert again.ledger.head == finished[0].ledger.head


def test_failed_experiment_is_retained_and_the_investigation_continues(small_case):
    env, truth = small_case("missing")

    def broken(rows):
        raise RuntimeError("lab closed")

    env.remeasure_deployment = broken
    env.audit_training_labels = broken
    inv = run_investigation(env, truth.where,
                            replace(FAST, planner=PlannerConfig(budget=40)))
    failed = [r for r in inv.ledger.records if r.status == "failed"]
    assert failed and all("lab closed" in r.interpretation for r in failed)
    assert all(r.outcome is None for r in failed)
    assert any(r.status == "completed" for r in inv.ledger.records)


def test_summary_states_its_conditions(finished):
    text = summarise(finished[0])
    assert "Verdict:" in text and "Posterior:" in text


# --- repair -------------------------------------------------------------------------------

def _conclude(verdict, *credible):
    post = {m: (0.95 / len(credible) if m in credible else 0.0) for m in Mechanism}
    return Conclusion(verdict, post, credible, (), (), 0.0, 0.0)


def test_repair_proposal_follows_the_diagnosis():
    s, u = Verdict.SUPPORTED, Verdict.EXHAUSTED
    assert propose_repair(_conclude(s, Mechanism.SHORTCUT)) == "drop_suspect_feature"
    assert propose_repair(_conclude(s, Mechanism.INTRINSIC)) is None
    assert propose_repair(_conclude(Verdict.UNMODELLED, Mechanism.UNMODELLED)) is None
    # Cause unresolved, but both candidates call for the same action.
    assert propose_repair(_conclude(u, Mechanism.LABEL, Mechanism.CONCEPT)) \
        == "use_deployment_slice"
    assert propose_repair(_conclude(u, Mechanism.LABEL, Mechanism.SHORTCUT)) is None


class _Scripted:
    """Model whose error rate is set separately inside and outside a slice."""

    def __init__(self, y, inside, err_in, err_out, seed):
        u = np.random.default_rng(seed).random(len(y))
        wrong = np.where(inside, u < err_in, u < err_out)
        self.p = np.where(wrong, 1 - y, y) * 0.8 + 0.1

    def predict_proba(self, x):
        return np.column_stack([1 - self.p, self.p])


@pytest.mark.parametrize(("inside_after", "outside_after", "expected"), [
    (0.20, 0.15, Decision.ACCEPT),
    (0.20, 0.25, Decision.REJECT),
    (0.50, 0.15, Decision.INCONCLUSIVE),
    (0.65, 0.15, Decision.REJECT)])
def test_verifier_decisions(inside_after, outside_after, expected):
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(6000, 4)), rng.integers(0, 2, 6000)
    where = Slice((Condition(0, ">", 0.8),))
    inside = where.mask(x)
    cols = (0, 1, 2, 3)
    before = Predictor(_Scripted(y, inside, 0.5, 0.15, 1), cols)
    after = Predictor(_Scripted(y, inside, inside_after, outside_after, 1), cols)
    report = verify_repair("r", before, after, x, y, where)
    assert report.decision is expected and report.reasons


def test_verifier_rarely_accepts_a_useless_repair():
    rng = np.random.default_rng(0)
    where = Slice((Condition(0, ">", 0.8),))
    accepted = 0
    for k in range(200):
        x, y = rng.normal(size=(3000, 3)), rng.integers(0, 2, 3000)
        inside = where.mask(x)
        a, b = (Predictor(_Scripted(y, inside, 0.4, 0.05, s), (0, 1, 2)) for s in (k, k + 999))
        accepted += verify_repair("r", a, b, x, y, where).decision is Decision.ACCEPT
    assert accepted <= 20  # nominal one-sided level is 5%, i.e. about 10


def test_calibration_error_of_perfect_and_broken_forecasts():
    rng = np.random.default_rng(0)
    p = rng.random(50_000)
    y = (rng.random(50_000) < p).astype(int)
    assert expected_calibration_error(p, y) < 0.02
    assert expected_calibration_error(np.full(1000, 0.9), np.zeros(1000, int)) \
        == pytest.approx(0.9)


def test_baseline_uses_all_columns(small_case):
    env, truth = small_case("none")
    assert baseline(RepairContext(env, truth.where, LEARNER, 0)).columns == tuple(range(8))


def test_site_data_rejects_inconsistent_shapes():
    with pytest.raises(ValueError):
        SiteData(np.zeros((3, 2)), np.zeros(2, int), np.zeros((3, 2)), np.zeros(3, int))


def test_twins_whose_fault_empties_the_slice_are_discarded(monkeypatch, small_case):
    """Regression: the first real-data run crashed when a fault moved rows out of the slice."""
    from empirica import twin

    env, truth = small_case("missing")
    original, calls = twin.reproduces, []

    def sometimes_empty(bench, target):
        calls.append(1)
        if len(calls) % 3 == 0:
            raise EmptySliceError("emptied")
        return original(bench, target)

    monkeypatch.setattr(twin, "reproduces", sometimes_empty)
    kw = {"candidates": 9, "seed": 0, "mechanisms": (Mechanism.MISSING,)}
    sims = simulate_outcomes(env, truth.where, LEARNER, worlds=4, **kw)
    assert np.isfinite(sims).all()
    with pytest.raises(EmptySliceError, match="only 6 of 9"):
        calls.clear()
        simulate_outcomes(env, truth.where, LEARNER, worlds=8, **kw)
