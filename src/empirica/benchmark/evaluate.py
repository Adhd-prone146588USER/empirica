"""Evaluator: replays policies over collected cases and grades them against sealed truth.

Grading rewards mechanism recovery, not plausible prose:

* identifiable case: ``correct`` only if the true mechanism is *supported*;
* unidentifiable case: ``correct`` only if the investigator declines to choose and keeps the
  truth in its credible set. Naming the true mechanism here is graded ``overclaim``, since the
  available evidence cannot justify it;
* open-set case: ``correct`` only if flagged as fitting no listed cause (that flag is an
  abstention, so on an identifiable case it is graded ``abstain``, and its rate is reported);
* compound case: ``partial`` for naming one true component;
* declining on an identifiable case is ``abstain``; naming a false cause is ``wrong``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from empirica.benchmark.generator import SCENARIOS, Scenario
from empirica.experiments import EXPERIMENTS
from empirica.hypotheses import MODELLED, Cause, Compound, Mechanism, parts_of
from empirica.inference import EvidenceConfig, EvidenceModel
from empirica.investigation import EngineConfig, combined_prior, second_stage
from empirica.planner import (
    DEFAULT_POLICY,
    Conclusion,
    PlannerConfig,
    Policy,
    Verdict,
    credible_set,
    investigate,
)
from empirica.repair import REPAIRS_FOR, relevant_repairs
from empirica.twin import MATERIAL_EFFECT

COSTS = {n: s.cost for n, s in EXPERIMENTS.items()}
FULL_COST = sum(COSTS.values())
ALL_SCENARIOS: tuple[Scenario, ...] = SCENARIOS


@dataclass(frozen=True)
class CaseData:
    scenario: Scenario
    seed: int
    observations: dict[str, float]
    outcomes: dict[str, float]
    simulated: np.ndarray
    names: tuple[str, ...]
    overlap: float
    repairs: dict[str, Any]
    compounds: dict[str, np.ndarray] = field(default_factory=dict)
    # Does the injected fault raise true-slice error by 5 points over the fault-free twin case?
    material: bool = True


@dataclass(frozen=True)
class Study:
    path: str
    manifest: dict[str, Any]
    cases: tuple[CaseData, ...]
    missed: tuple[tuple[str, int], ...]
    findings: tuple[dict[str, Any], ...]


def load_study(path: Path) -> Study:
    """Join visible and sealed files. Only the evaluator does this."""
    manifest = json.loads((path / "manifest.json").read_text())
    names = tuple(manifest["outcomes"])
    sealed = {(r := json.loads(line))["case_id"]: r
              for line in (path / "sealed.jsonl").read_text().splitlines()}
    by_name = {s.name: s for s in SCENARIOS}
    seeds = {json.loads(line)["case_id"]: json.loads(line)["seed"]
             for line in (path / "visible.jsonl").read_text().splitlines()}
    clean = {seeds[k]: s["repairs"]["before"]["slice"] for k, s in sealed.items()
             if s["scenario"] == "none" and "repairs" in s}
    cases, missed, findings = [], [], []
    for line in (path / "visible.jsonl").read_text().splitlines():
        v = json.loads(line)
        s = sealed[v["case_id"]]
        base = by_name[s["scenario"]]
        for f, overlap in zip(v["findings"], s["overlaps"], strict=True):
            findings.append({**f, "scenario": base.name, "seed": v["seed"], "overlap": overlap})
        # Variants that withhold an experiment share data with the full-menu case.
        variants = [t for t in SCENARIOS if t.faults == base.faults]
        for t in variants:
            if v["slice"] is None:
                missed.append((t.name, v["seed"]))
                continue
            first = next((o for f, o in zip(v["findings"], s["overlaps"], strict=True)
                          if f["slice"] == v["slice"]), 1.0)
            cases.append(CaseData(t, v["seed"], v["observations"], v["outcomes"],
                                  np.array(v["simulated"]), names, first, s["repairs"],
                                  {k: np.array(a) for k, a in v.get("compounds", {}).items()},
                                  base.name == "none" or s["repairs"]["before"]["slice"]
                                  - clean.get(v["seed"], 0.0) >= MATERIAL_EFFECT))
    order = {s.name: i for i, s in enumerate(SCENARIOS)}
    cases.sort(key=lambda c: (order[c.scenario.name], c.seed))
    return Study(str(path), manifest, tuple(cases), tuple(missed), tuple(findings))


@dataclass(frozen=True)
class Graded:
    scenario: str
    family: str
    seed: int
    verdict: str
    leading: str
    confidence: float
    grade: str
    brier: float
    cost: float
    n_experiments: int
    repairs: tuple[str, ...]
    material: bool = True


def grade(scenario: Scenario, verdict: Verdict, leading: Cause,
          credible: Iterable[Cause]) -> str:
    truth, family = scenario.truth, scenario.family
    if verdict is not Verdict.SUPPORTED:
        if family == "open_set" and verdict is Verdict.NO_FIT:
            return "correct"
        if family == "unidentifiable":
            kept = {p for c in credible for p in parts_of(c)}
            return "correct" if truth <= kept else "wrong_set"
        return "abstain"
    named = parts_of(leading)
    if family == "unidentifiable":
        return "overclaim" if named <= truth else "wrong"
    if named == truth:
        return "correct"
    return "partial" if named < truth else "wrong"


def _brier(scenario: Scenario, posterior: dict[Cause, float]) -> float:
    """Multiclass Brier score. For equivalent mechanisms the ideal forecast splits evenly."""
    target: tuple[Cause, ...] = scenario.equivalent or tuple(scenario.truth)
    if scenario.family == "compound":
        target = (Compound.of(*scenario.truth),)
    keys = set(posterior) | set(target)
    return float(sum((posterior.get(m, 0.0) - (1 / len(target) if m in target else 0.0)) ** 2
                     for m in keys))


def _parse(name: str) -> Compound:
    first, second = name.split(" + ")
    return Compound.of(Mechanism(first), Mechanism(second))


def _single_model(simulated: np.ndarray, names: tuple[str, ...],
                  evidence: EvidenceConfig | None = None) -> EvidenceModel:
    return EvidenceModel(simulated, names, evidence, prior=combined_prior(EngineConfig(), 0))


def compounds_needed(simulated: np.ndarray, observations: dict[str, float],
                     outcomes: dict[str, float], withheld: tuple[str, ...]
                     ) -> tuple[Compound, ...]:
    """The compounds the default engine would go on to simulate, if any."""
    model = _single_model(simulated, (*observations, *outcomes))
    first = investigate(model, observations,
                        {n: c for n, c in COSTS.items() if n not in withheld},
                        lambda n: outcomes[n], withheld=withheld)
    if first.verdict is not Verdict.NO_FIT:
        return ()
    return second_stage(model, {**observations, **{s.experiment: s.outcome for s in first.steps}})


def replay(case: CaseData, policy: Policy = DEFAULT_POLICY,
           evidence: EvidenceConfig | None = None, planner: PlannerConfig | None = None,
           seed: int = 0, compounds: bool = True) -> Conclusion:
    """Run the engine's decision procedure on cached evidence, both stages."""
    planner, withheld = planner or PlannerConfig(), case.scenario.withheld
    model = _single_model(case.simulated, case.names, evidence)
    menu = {n: c for n, c in COSTS.items() if n not in withheld}
    first = investigate(model, case.observations, menu, lambda n: case.outcomes[n], planner,
                        policy, withheld, seed)
    if first.verdict is not Verdict.NO_FIT or not compounds:
        return first
    seen = {**case.observations, **{s.experiment: s.outcome for s in first.steps}}
    pairs = tuple(p for p in second_stage(model, seen) if str(p) in case.compounds)
    if not pairs:
        return first
    both = np.concatenate([case.simulated, np.stack([case.compounds[str(p)] for p in pairs])])
    wider = EvidenceModel(both, case.names, evidence, (*MODELLED, *pairs),
                          combined_prior(EngineConfig(), len(pairs)))
    second = investigate(wider, seen, {n: c for n, c in menu.items() if n not in seen},
                         lambda n: case.outcomes[n],
                         replace(planner, budget=planner.budget - first.spent), policy, withheld,
                         seed)
    return replace(second, steps=(*first.steps, *second.steps), spent=first.spent + second.spent)


def score_policy(study: Study, policy: Policy = DEFAULT_POLICY,
                 evidence: EvidenceConfig | None = None, planner: PlannerConfig | None = None,
                 seed: int = 0, compounds: bool = True) -> list[Graded]:
    out = []
    for case in study.cases:
        c = replay(case, policy, evidence, planner, seed, compounds)
        out.append(Graded(case.scenario.name, case.scenario.family, case.seed, str(c.verdict),
                          str(c.leading), c.posterior[c.leading],
                          grade(case.scenario, c.verdict, c.leading, c.credible_set),
                          _brier(case.scenario, c.posterior), c.spent, len(c.steps),
                          relevant_repairs(c), case.material))
    return out


def score_rule(study: Study, name: str,
               rule: Callable[[CaseData], tuple[Mechanism, float, float]]) -> list[Graded]:
    """Score a baseline that always names one mechanism: returns (mechanism, confidence, cost)."""
    del name
    out = []
    for case in study.cases:
        m, confidence, cost = rule(case)
        verdict = Verdict.NO_FIT if m is Mechanism.UNMODELLED else Verdict.SUPPORTED
        rest = (1 - confidence) / len(MODELLED)
        posterior: dict[Cause, float] = dict.fromkeys(
            (*MODELLED, Mechanism.UNMODELLED), rest)
        posterior[m] = confidence
        out.append(Graded(case.scenario.name, case.scenario.family, case.seed, str(verdict),
                          str(m), confidence, grade(case.scenario, verdict, m, (m,)),
                          _brier(case.scenario, posterior), cost,
                          0 if cost == 0 else len(COSTS) - len(case.scenario.withheld),
                          REPAIRS_FOR[m], case.material))
    return out


def _available_cost(case: CaseData) -> float:
    return FULL_COST - sum(COSTS[w] for w in case.scenario.withheld)


def expert_rule(case: CaseData) -> tuple[Mechanism, float, float]:
    """Hand-written checklist run after *every* available experiment.

    Direct measurements first (over 20% disagreement is decisive); otherwise credit the
    intervention with the largest error reduction above 4 points; otherwise call it intrinsic.
    """
    o, off = case.outcomes, case.scenario.withheld

    def rate(name: str) -> float:
        return 0.0 if name in off else float(np.sin(o[name]) ** 2)

    cost = _available_cost(case)
    if rate("audit_labels") > 0.20:
        return Mechanism.LABEL, 1.0, cost
    if rate("remeasure") > 0.20:
        return Mechanism.MISSING, 1.0, cost
    effect = {Mechanism.SHORTCUT: o["ablate_feature"], Mechanism.UNDERFIT: o["raise_capacity"],
              Mechanism.COVARIATE: o["acquire_train"], Mechanism.CONCEPT: o["refit_deploy"]}
    best = max(effect, key=lambda m: effect[m])
    return (best, 1.0, cost) if effect[best] > 0.04 else (Mechanism.INTRINSIC, 1.0, cost)


def _forest_posterior(case: CaseData) -> dict[Cause, float]:
    keep = [i for i, n in enumerate(case.names) if n not in case.scenario.withheld]
    h, r, _ = case.simulated.shape
    forest = RandomForestClassifier(200, min_samples_leaf=2, random_state=0)
    forest.fit(case.simulated[:, :, keep].reshape(h * r, -1), np.repeat(np.arange(h), r))
    values = {**case.observations, **case.outcomes}
    p = forest.predict_proba(np.array([[values[case.names[i]] for i in keep]]))[0]
    return {**dict(zip(MODELLED, p.tolist(), strict=True)), Mechanism.UNMODELLED: 0.0}


def forest_on_twins(case: CaseData) -> tuple[Mechanism, float, float]:
    """Random forest trained on the same twins, given all available outcomes at once."""
    p = _forest_posterior(case)
    best = max(MODELLED, key=lambda m: p[m])
    return best, p[best], _available_cost(case)


def selective_forest(study: Study, thresholds: Iterable[float]) -> dict[float, list[Graded]]:
    """The same forest, allowed to decline when its top probability is below a threshold.

    When it declines, its credible set is the smallest set holding 90% of its probability,
    exactly as for the engine.
    """
    thresholds = tuple(thresholds)
    out: dict[float, list[Graded]] = {t: [] for t in thresholds}
    for case in study.cases:
        p = _forest_posterior(case)
        best = max(p, key=lambda m: p[m])
        for t in thresholds:
            verdict = Verdict.SUPPORTED if p[best] >= t else Verdict.EXHAUSTED
            out[t].append(Graded(
                case.scenario.name, case.scenario.family, case.seed, str(verdict), str(best),
                p[best], grade(case.scenario, verdict, best, credible_set(p, 0.9)),
                _brier(case.scenario, p), _available_cost(case),
                len(COSTS) - len(case.scenario.withheld), (), case.material))
    return out


def observational_guess(case: CaseData) -> tuple[Mechanism, float, float]:
    """Full-strength Bayes on passive summaries only: the 'plausible explanation' baseline."""
    model = EvidenceModel(case.simulated, case.names, EvidenceConfig(observation_weight=1.0))
    p = np.exp(model.log_posterior(case.observations))
    best = (*MODELLED, Mechanism.UNMODELLED)[int(p.argmax())]
    return best, float(p.max()), 0.0


def rates(rows: list[Graded], family: str) -> dict[str, float]:
    sub = [r for r in rows if r.family == family]
    names = ("correct", "partial", "abstain", "overclaim", "wrong_set", "wrong")
    return {g: sum(r.grade == g for r in sub) / max(len(sub), 1) for g in names}


def seed_bootstrap(rows: list[Graded], stat: Callable[[list[Graded]], float],
                   draws: int = 2000) -> tuple[float, float]:
    """95% interval resampling seeds, because cases sharing a seed share a population."""
    by_seed: dict[int, list[Graded]] = defaultdict(list)
    for r in rows:
        by_seed[r.seed].append(r)
    seeds = sorted(by_seed)
    rng = np.random.default_rng(0)
    values = [stat([r for s in rng.choice(seeds, len(seeds)) for r in by_seed[s]])
              for _ in range(draws)]
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def summary(rows: list[Graded]) -> dict[str, Any]:
    """Headline metrics for one policy."""
    rows = [r for r in rows if r.family != "blind_spot"]
    ident = [r for r in rows if r.family == "identifiable"]
    single = [r for r in rows if r.family in ("identifiable", "open_set")]
    named = [r for r in rows if r.verdict == Verdict.SUPPORTED]

    def frac(xs: list[Graded], *grades: str) -> float:
        return sum(r.grade in grades for r in xs) / max(len(xs), 1)

    def calibration(xs: list[Graded]) -> float:
        """Expected calibration error of the leading mechanism's probability."""
        truth = {s.name: s.truth for s in SCENARIOS}
        conf = np.array([r.confidence for r in xs])
        hit = np.array([{r.leading} == {str(m) for m in truth[r.scenario]} for r in xs],
                       dtype=float)
        which = np.minimum((conf * 5).astype(int), 4)
        return float(sum(abs(conf[which == b].mean() - hit[which == b].mean())
                         * (which == b).mean() for b in range(5) if (which == b).any()))

    return {
        "families": {f: rates(rows, f) for f in
                     ("identifiable", "unidentifiable", "open_set", "compound")},
        "identifiable_correct_ci": seed_bootstrap(ident, lambda x: frac(x, "correct")),
        "identifiable_material_correct": frac([r for r in ident if r.material], "correct"),
        "n_identifiable_material": sum(r.material for r in ident),
        "false_claim_rate": frac(rows, "wrong", "overclaim"),
        "false_claim_ci": seed_bootstrap(rows, lambda x: frac(x, "wrong", "overclaim")),
        "claims_wrong_or_unjustified": frac(named, "wrong", "overclaim"),
        "brier": float(np.mean([r.brier for r in rows])),
        "calibration_error": calibration(single),
        "mean_cost": float(np.mean([r.cost for r in rows])),
        "mean_cost_identifiable": float(np.mean([r.cost for r in ident])),
        "mean_experiments": float(np.mean([r.n_experiments for r in rows])),
        "no_fit_rate_identifiable": sum(r.verdict == Verdict.NO_FIT for r in ident)
        / max(len(ident), 1),
        "n": len(rows),
    }


def per_scenario(rows: list[Graded]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for s in SCENARIOS:
        sub = [r for r in rows if r.scenario == s.name]
        if sub:
            counts: dict[str, int] = defaultdict(int)
            for r in sub:
                counts[r.grade] += 1
            leads: dict[str, int] = defaultdict(int)
            for r in sub:
                leads[r.leading] += 1
            out[s.name] = {"family": s.family, "n": len(sub), "grades": dict(counts),
                           "leading": dict(leads), "cost": float(np.mean([r.cost for r in sub]))}
    return out


_DEFAULT = PlannerConfig()
# (evidence settings, planner settings, policy, compound stage)
Variant = tuple[EvidenceConfig, PlannerConfig, Policy, bool]
V02_RULES: Variant = (
    EvidenceConfig(), replace(_DEFAULT, budget=16.0, decisive_separation=np.inf,
                              adequacy_level=0.0), Policy.BUDGETED_SET, False)
ABLATIONS: dict[str, Variant] = {
    "full engine": (EvidenceConfig(), _DEFAULT, DEFAULT_POLICY, True),
    "no decisive-test rule": (EvidenceConfig(), replace(_DEFAULT, decisive_separation=np.inf),
                              DEFAULT_POLICY, True),
    "no adequacy check": (EvidenceConfig(), replace(_DEFAULT, adequacy_level=0.0),
                          DEFAULT_POLICY, True),
    "no compound stage": (EvidenceConfig(), _DEFAULT, DEFAULT_POLICY, False),
    "independent likelihoods": (EvidenceConfig(independent=True), _DEFAULT, DEFAULT_POLICY, True),
    "observations at full weight": (EvidenceConfig(observation_weight=1.0), _DEFAULT,
                                    DEFAULT_POLICY, True),
    "no intervention requirement": (EvidenceConfig(), replace(_DEFAULT, min_bayes_factor=1e-300),
                                    DEFAULT_POLICY, True),
}


def score_variant(study: Study, variant: Variant) -> list[Graded]:
    evidence, planner, policy, compounds = variant
    return score_policy(study, policy, evidence, planner, compounds=compounds)


def rank_by_estimate(case: CaseData, names: Iterable[str] | None = None) -> str | None:
    """Best repair by investigator-side estimate, or none if no estimate is positive."""
    pool = [n for n in (case.repairs if names is None else names) if n != "before"]
    best = max(pool, key=lambda n: case.repairs[n]["estimate"], default=None)
    return best if best is not None and case.repairs[best]["estimate"] > 0 else None


def repair_table(study: Study, chosen: dict[tuple[str, int], str | None]) -> dict[str, Any]:
    """Final-test consequences of a repair policy, with and without the verifier gate."""
    out: dict[str, Any] = {}
    for gate in (False, True):
        slice_gain, worst, overall, applied, harmful = [], [], [], 0, 0
        for case in study.cases:
            if case.scenario.withheld:
                continue
            before = case.repairs["before"]
            name = chosen.get((case.scenario.name, case.seed))
            result = case.repairs[name] if name else None
            if result is None or (gate and result["decision"] != "accept"):
                slice_gain.append(0.0)
                worst.append(0.0)
                overall.append(0.0)
                continue
            after = result["final"]
            applied += 1
            slice_gain.append(before["slice"] - after["slice"])
            overall.append(before["overall"] - after["overall"])
            worst.append(before["worst_group"] - after["worst_group"])
            harmful += after["slice"] > before["slice"] or (
                after["outside"] > before["outside"] + 0.01)
        out["verified" if gate else "ungated"] = {
            "applied": applied, "harmful": int(harmful), "n": len(slice_gain),
            "mean_slice_gain": float(np.mean(slice_gain)),
            "mean_overall_gain": float(np.mean(overall)),
            "mean_worst_group_gain": float(np.mean(worst))}
    return out


def with_budget(planner: PlannerConfig, budget: float) -> PlannerConfig:
    return replace(planner, budget=budget)
