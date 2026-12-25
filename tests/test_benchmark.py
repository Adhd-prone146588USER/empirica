"""Benchmark contract: determinism, isolation of truth and designed equivalences."""

import ast
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import ks_2samp

import empirica
from empirica.benchmark import SCENARIOS, CaseConfig, make_case
from empirica.benchmark.generator import (
    Environment,
    ExperimentUnavailable,
    Fault,
    World,
)
from empirica.hypotheses import Mechanism

SRC = Path(empirica.__file__).parent
ENGINE = ("types", "learner", "discovery", "hypotheses", "experiments", "twin", "inference",
          "planner", "investigation", "repair", "ledger", "tabular", "metrics", "monitoring",
          "timeseries", "torch_models")
BY_NAME = {s.name: s for s in SCENARIOS}


def _arrays(env):
    d = env.data
    return (d.x_train, d.y_train, d.x_deploy, d.y_deploy, *env.search, *env.verification)


def test_same_seed_same_case_and_different_seed_different_case(small_case):
    a, b, c = small_case("missing"), small_case("missing"), small_case("missing", 4)
    for x, y in zip(_arrays(a[0]), _arrays(b[0]), strict=True):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(a[1].x_final, b[1].x_final)
    assert not np.array_equal(a[0].data.x_train, c[0].data.x_train)


@pytest.mark.parametrize("module", ENGINE)
def test_engine_modules_never_import_the_benchmark(module):
    tree = ast.parse((SRC / f"{module}.py").read_text())
    names = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    names += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not [n for n in names if "benchmark" in n]


def test_environment_exposes_no_truth(small_case):
    env, _ = small_case("label_random")
    allowed = {"withheld", "search", "verification", "usage", "_data", "_audit", "_remeasure",
               "_acquire"}
    assert set(vars(env)) == allowed
    assert not any(isinstance(v, World) for v in vars(env).values())


def test_partitions_do_not_share_rows(small_case):
    env, truth = small_case("none")
    parts = [env.data.x_train, env.search[0], env.data.x_deploy, env.verification[0],
             truth.x_final]
    rows = np.vstack(parts)
    assert len(np.unique(rows, axis=0)) == len(rows)


def test_measurements_are_metered_and_can_be_withheld(small_case):
    env, _ = small_case("label_systematic__no_audit")
    with pytest.raises(ExperimentUnavailable):
        env.audit_training_labels(np.arange(5))
    env.remeasure_deployment(np.arange(7))
    assert env.usage == {"remeasure": 7}


@pytest.mark.parametrize(("left", "right", "probe"), [
    (Fault.LABEL_SYSTEMATIC, Fault.CONCEPT_REVERSE, "audit"),
    (Fault.MISSING, Fault.CONCEPT_DECOUPLE, "remeasure")])
def test_equivalent_faults_match_in_data_but_differ_in_the_decisive_measurement(
        left, right, probe):
    """Deployment laws agree (up to the sign symmetry of the random rule).

    Training data carries a weak clue for the label/concept pair through the proxy feature; see
    docs/TECHNICAL_REPORT.md, "Is the benchmark sound?".
    """
    config = CaseConfig(n_train=20_000, n_experiment=20_000, n_search=100, n_verify=100)
    worlds = [World(BY_NAME[str(f)], 5) for f in (left, right)]
    if probe == "audit":  # train and deployment rules trade places: align the sign
        worlds[1].sign[4] *= -1
    envs = [Environment(w, config, 5, ()) for w in worlds]
    inside = [worlds[0].where.mask(e.data.x_deploy) for e in envs]
    for j in range(8):
        for k in (0, 1):
            a, b = (e.data.x_deploy[m & (e.data.y_deploy == k), j]
                    for e, m in zip(envs, inside, strict=True))
            assert ks_2samp(a, b).pvalue > 1e-4
    if probe == "audit":
        rate = [(e.audit_training_labels(r) != e.data.y_train[r]).mean() for e, r in
                ((e, np.flatnonzero(worlds[0].where.mask(e.data.x_train))) for e in envs)]
    else:
        f = worlds[0].f
        rate = [(np.abs(e.remeasure_deployment(r)[:, f] - e.data.x_deploy[r, f]) > 0.5).mean()
                for e, r in ((e, np.flatnonzero(m)) for e, m in zip(envs, inside, strict=True))]
    assert rate[0] > 0.3 and rate[1] < 0.1


def test_scenario_families_and_truth():
    assert BY_NAME["none"].truth == {Mechanism.INTRINSIC}
    assert BY_NAME["missing__no_remeasure"].family == "unidentifiable"
    assert BY_NAME["train_feature_corruption"].family == "open_set"
    assert BY_NAME["deploy_label_error"].family == "blind_spot"
    assert BY_NAME["covariate+missing"].family == "compound"
    for s in SCENARIOS:
        assert not s.equivalent or s.truth <= set(s.equivalent)


def test_covariate_fault_thins_the_slice_in_training_only(small_case):
    env, truth = small_case("covariate")
    train, deploy = (truth.where.mask(x).mean() for x in (env.data.x_train, env.data.x_deploy))
    assert train < 0.3 * deploy


def test_blinded_faults_keep_their_contract():
    """The independently designed track: deterministic, and its twin faults are exact twins."""
    from empirica.benchmark.independent import INDEPENDENT_SCENARIOS, IndependentWorld

    config = CaseConfig(n_train=800, n_search=300, n_experiment=600, n_verify=300, n_final=500)
    names = {s.name for s in INDEPENDENT_SCENARIOS}
    assert {"label_systematic__no_audit", "missing__no_remeasure"} <= names

    def case(name):
        s = BY_NAME[name]
        return make_case(s, 11, config, IndependentWorld(s, 11))

    for a, b in (("label_systematic", "concept_reverse"), ("missing", "concept_decouple")):
        for left, right in zip(_arrays(case(a)[0]), _arrays(case(b)[0]), strict=True):
            np.testing.assert_array_equal(left, right)
    env, truth = case("label_systematic")
    other, _ = case("concept_reverse")
    rows = np.flatnonzero(truth.where.mask(env.data.x_train))
    wrong, fine = ((e.audit_training_labels(rows) != e.data.y_train[rows]).mean()
                   for e in (env, other))
    assert wrong > 0.2 > fine
