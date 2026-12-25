"""Grading rules, study persistence and reporting."""

import json

import numpy as np
import pytest

from empirica.benchmark import SCENARIOS, CaseConfig
from empirica.benchmark.evaluate import (
    FULL_COST,
    CaseData,
    expert_rule,
    grade,
    load_study,
    score_policy,
    summary,
)
from empirica.benchmark.report import build_report, to_markdown
from empirica.benchmark.study import StudyConfig, run_study
from empirica.experiments import OBSERVATIONS
from empirica.hypotheses import Compound
from empirica.hypotheses import Mechanism as M
from empirica.planner import Policy, Verdict
from empirica.twin import OUTCOMES

BY_NAME = {s.name: s for s in SCENARIOS}
S, U, N = Verdict.SUPPORTED, Verdict.EXHAUSTED, Verdict.NO_FIT
PAIR = Compound.of(M.LABEL, M.SHORTCUT)


@pytest.mark.parametrize(("scenario", "verdict", "leading", "credible", "expected"), [
    ("label_random", S, M.LABEL, (M.LABEL,), "correct"),
    ("label_random", S, M.CONCEPT, (M.CONCEPT,), "wrong"),
    ("label_random", U, M.LABEL, (M.LABEL, M.CONCEPT), "abstain"),
    ("none", S, M.INTRINSIC, (M.INTRINSIC,), "correct"),
    # Right answer, but the evidence could not have justified it.
    ("label_systematic__no_audit", S, M.LABEL, (M.LABEL,), "overclaim"),
    ("label_systematic__no_audit", U, M.CONCEPT, (M.CONCEPT, M.LABEL), "correct"),
    ("label_systematic__no_audit", U, M.CONCEPT, (M.CONCEPT, M.MISSING), "wrong_set"),
    ("train_feature_corruption", N, M.UNMODELLED, (M.UNMODELLED,), "correct"),
    ("train_feature_corruption", S, M.LABEL, (M.LABEL,), "wrong"),
    ("label_random+shortcut", S, M.SHORTCUT, (M.SHORTCUT,), "partial"),
    ("label_random+shortcut", S, PAIR, (PAIR,), "correct"),
    # Blaming an innocent second cause is a false claim, even though the first is right.
    ("label_random", S, PAIR, (PAIR,), "wrong"),
    # "Nothing listed fits" is an abstention: right only when that is true.
    ("label_random", N, M.UNMODELLED, (M.UNMODELLED,), "abstain"),
])
def test_grading_rewards_justified_answers_only(scenario, verdict, leading, credible, expected):
    assert grade(BY_NAME[scenario], verdict, leading, credible) == expected


def test_expert_checklist_reads_measurements_before_effects():
    outcomes = dict.fromkeys(OUTCOMES, 0.0)
    outcomes |= {"audit_labels": np.arcsin(np.sqrt(0.5)), "refit_deploy": 0.3}
    case = CaseData(BY_NAME["label_random"], 0, dict.fromkeys(OBSERVATIONS, 0.0), outcomes,
                    np.zeros((7, 4, len(OUTCOMES))), OUTCOMES, 1.0, {})
    assert expert_rule(case)[0] is M.LABEL
    outcomes["audit_labels"] = 0.0
    assert expert_rule(case)[0] is M.CONCEPT
    outcomes["refit_deploy"] = 0.0
    assert expert_rule(case)[0] is M.INTRINSIC


@pytest.fixture(scope="module")
def tiny_study(tmp_path_factory):
    path = tmp_path_factory.mktemp("study")
    config = StudyConfig(seeds=(1, 2), worlds=6, candidates=8, oracle_slice=True,
                         case=CaseConfig(1200, 600, 900, 900, 1500))
    scenarios = (BY_NAME["label_systematic"], BY_NAME["none"], BY_NAME["missing"],
                 BY_NAME["train_feature_corruption"])
    run_study(config, path, 2, scenarios)
    return path, config, scenarios


def test_visible_file_contains_no_truth(tiny_study):
    text = (tiny_study[0] / "visible.jsonl").read_text()
    for s in tiny_study[2]:
        assert f'"{s.name}"' not in text
    assert "true_slice" not in text and "repairs" not in text


def test_study_resumes_without_duplicates_and_rejects_other_settings(tiny_study):
    path, config, scenarios = tiny_study
    before = (path / "visible.jsonl").read_text()
    run_study(config, path, 2, scenarios)
    assert (path / "visible.jsonl").read_text() == before
    with pytest.raises(ValueError, match="different study"):
        run_study(StudyConfig(seeds=(1, 2)), path, 2, scenarios)


def test_withheld_variants_are_graded_on_shared_evidence(tiny_study):
    study = load_study(tiny_study[0])
    names = {c.scenario.name for c in study.cases}
    assert "label_systematic__no_audit" in names and "missing__no_remeasure" in names
    for r in score_policy(study, Policy.EXHAUSTIVE):
        assert r.cost <= FULL_COST - (6.0 if "__no_" in r.scenario else 0.0)


def test_report_is_deterministic_and_complete(tiny_study):
    a, b = (build_report(tiny_study[0]) for _ in range(2))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    text = to_markdown(a, "T")
    for heading in ("## Diagnosis", "## Ablations", "## Budget", "## Repairs", "## Checks"):
        assert heading in text


def test_summary_excludes_the_blind_spot(tiny_study):
    rows = score_policy(load_study(tiny_study[0]), Policy.BUDGETED_SET)
    extra = [type(rows[0])(**{**vars(rows[0]), "family": "blind_spot", "grade": "wrong"})]
    assert summary(rows + extra)["false_claim_rate"] == summary(rows)["false_claim_rate"]
