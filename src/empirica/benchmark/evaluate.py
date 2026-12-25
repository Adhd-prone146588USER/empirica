"""Evaluator: replays policies over collected cases and grades them against sealed truth.

Grading rewards mechanism recovery, not plausible prose:

* identifiable case: ``correct`` only if the true mechanism is *supported*;
* unidentifiable case: ``correct`` only if the investigator declines to choose and keeps the
  truth in its credible set. Naming the true mechanism here is graded ``overclaim``, since the
  available evidence cannot justify it;
* open-set case: ``correct`` only for "none of the above";
* compound case: ``partial`` for naming one true component;
* declining on an identifiable case is ``abstain``; naming a false cause is ``wrong``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from empirica.benchmark.generator import SCENARIOS, Scenario
from empirica.experiments import EXPERIMENTS
from empirica.hypotheses import MODELLED, Mechanism
from empirica.inference import EvidenceConfig, EvidenceModel
from empirica.planner import (
    Conclusion,
    PlannerConfig,
    Policy,
    Verdict,
    credible_set,
    investigate,
)
from empirica.repair import REPAIR_FOR, propose_repair

COSTS = {n: s.cost for n, s in EXPERIMENTS.items()}
FULL_COST = sum(COSTS.values())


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
                                  np.array(v["simulated"]), names, first, s["repairs"]))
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
    repair: str | None


def grade(scenario: Scenario, verdict: Verdict, leading: Mechanism,
          credible: Iterable[Mechanism]) -> str:
    truth, family = scenario.truth, scenario.family
    named = verdict in (Verdict.SUPPORTED, Verdict.UNMODELLED)
    if family == "unidentifiable":
        if named:
            return "overclaim" if leading in truth else "wrong"
        return "correct" if truth <= set(credible) else "wrong_set"
    if not named:
        return "abstain"
    if leading not in truth:
        return "wrong"
    return "partial" if family == "compound" else "correct"


def _brier(scenario: Scenario, posterior: dict[Mechanism, float]) -> float:
    """Multiclass Brier score. For equivalent mechanisms the ideal forecast splits evenly."""
    target = scenario.equivalent or tuple(scenario.truth)
    return float(sum((p - (1 / len(target) if m in target else 0.0)) ** 2
                     for m, p in posterior.items()))


def replay(case: CaseData, policy: Policy, evidence: EvidenceConfig, planner: PlannerConfig,
           seed: int = 0) -> Conclusion:
    withheld = case.scenario.withheld
    model = EvidenceModel(case.simulated, case.names, evidence)
    return investigate(model, case.observations,
                       {n: c for n, c in COSTS.items() if n not in withheld},
                       lambda n: case.outcomes[n], planner, policy, withheld, seed)


def score_policy(study: Study, policy: Policy, evidence: EvidenceConfig | None = None,
                 planner: PlannerConfig | None = None, seed: int = 0) -> list[Graded]:
    evidence, planner = evidence or EvidenceConfig(), planner or PlannerConfig()
    out = []
    for case in study.cases:
        c = replay(case, policy, evidence, planner, seed)
        out.append(Graded(case.scenario.name, case.scenario.family, case.seed, str(c.verdict),
                          str(c.leading), c.posterior[c.leading],
                          grade(case.scenario, c.verdict, c.leading, c.credible_set),
                          _brier(case.scenario, c.posterior), c.spent, len(c.steps),
                          propose_repair(c)))
    return out


def score_rule(study: Study, name: str,
               rule: Callable[[CaseData], tuple[Mechanism, float, float]]) -> list[Graded]:
    """Score a baseline that always names one mechanism: returns (mechanism, confidence, cost)."""
    del name
    out = []
    for case in study.cases:
        m, confidence, cost = rule(case)
        verdict = Verdict.UNMODELLED if m is Mechanism.UNMODELLED else Verdict.SUPPORTED
        rest = (1 - confidence) / len(MODELLED)
        posterior = dict.fromkeys((*MODELLED, Mechanism.UNMODELLED), rest)
        posterior[m] = confidence
        out.append(Graded(case.scenario.name, case.scenario.family, case.seed, str(verdict),
                          str(m), confidence, grade(case.scenario, verdict, m, (m,)),
                          _brier(case.scenario, posterior), cost,
                          0 if cost == 0 else len(COSTS) - len(case.scenario.withheld),
                          REPAIR_FOR[m]))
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


def _forest_posterior(case: CaseData) -> dict[Mechanism, float]:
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
    best = max(p, key=lambda m: p[m])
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
                len(COSTS) - len(case.scenario.withheld), None))
    return out


def observational_guess(case: CaseData) -> tuple[Mechanism, float, float]:
    """Full-strength Bayes on passive summaries only: the 'plausible explanation' baseline."""
    model = EvidenceModel(case.simulated, case.names, EvidenceConfig(observation_weight=1.0))
    p = np.exp(model.log_posterior(case.observations))
    return model.mechanisms[int(p.argmax())], float(p.max()), 0.0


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
    named = [r for r in rows if r.verdict in (Verdict.SUPPORTED, Verdict.UNMODELLED)]

    def frac(xs: list[Graded], *grades: str) -> float:
        return sum(r.grade in grades for r in xs) / max(len(xs), 1)

    def calibration(xs: list[Graded]) -> float:
        """Expected calibration error of the leading mechanism's probability."""
        truth = {s.name: s.truth for s in SCENARIOS}
        conf = np.array([r.confidence for r in xs])
        hit = np.array([Mechanism(r.leading) in truth[r.scenario] for r in xs], dtype=float)
        which = np.minimum((conf * 5).astype(int), 4)
        return float(sum(abs(conf[which == b].mean() - hit[which == b].mean())
                         * (which == b).mean() for b in range(5) if (which == b).any()))

    return {
        "families": {f: rates(rows, f) for f in
                     ("identifiable", "unidentifiable", "open_set", "compound")},
        "identifiable_correct_ci": seed_bootstrap(ident, lambda x: frac(x, "correct")),
        "false_claim_rate": frac(rows, "wrong", "overclaim"),
        "false_claim_ci": seed_bootstrap(rows, lambda x: frac(x, "wrong", "overclaim")),
        "claims_wrong_or_unjustified": frac(named, "wrong", "overclaim"),
        "brier": float(np.mean([r.brier for r in rows])),
        "calibration_error": calibration(single),
        "mean_cost": float(np.mean([r.cost for r in rows])),
        "mean_cost_identifiable": float(np.mean([r.cost for r in ident])),
        "mean_experiments": float(np.mean([r.n_experiments for r in rows])),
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


ABLATIONS: dict[str, tuple[EvidenceConfig, PlannerConfig]] = {
    "full engine": (EvidenceConfig(), PlannerConfig()),
    "independent likelihoods": (EvidenceConfig(independent=True), PlannerConfig()),
    "observations at full weight": (EvidenceConfig(observation_weight=1.0), PlannerConfig()),
    "observations ignored": (EvidenceConfig(observation_weight=0.0), PlannerConfig()),
    "no intervention requirement": (EvidenceConfig(), PlannerConfig(min_bayes_factor=1e-300)),
    "no 'none of the above'": (EvidenceConfig(unmodelled_prior=1e-9), PlannerConfig()),
}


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
