"""Live investigation of one slice: simulate twins, plan, execute, record, conclude."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from empirica.experiments import EXPERIMENTS, Outcome, Workbench, to_scale
from empirica.hypotheses import HYPOTHESES, Mechanism
from empirica.inference import EvidenceConfig, EvidenceModel
from empirica.learner import LearnerConfig
from empirica.ledger import ExperimentRecord, Ledger, code_version, data_version, digest
from empirica.planner import Conclusion, PlannerConfig, Policy, investigate
from empirica.twin import OUTCOMES, NuisancePrior, simulate_outcomes
from empirica.types import Site, Slice


@dataclass(frozen=True)
class EngineConfig:
    worlds: int = 16
    candidates: int = 64
    seed: int = 0
    learner: LearnerConfig = field(default_factory=LearnerConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    nuisance: NuisancePrior = field(default_factory=NuisancePrior)


@dataclass(frozen=True)
class Investigation:
    investigation_id: str
    where: Slice
    observations: dict[str, float]
    conclusion: Conclusion
    ledger: Ledger
    suspect_feature: int


def _statuses(posterior: dict[str, float], cfg: PlannerConfig) -> dict[str, str]:
    def label(p: float) -> str:
        if p >= cfg.support_threshold:
            return "supported"
        return "rejected" if p < cfg.reject_threshold else "unresolved"
    return {m: label(p) for m, p in posterior.items()}


def _interpret(name: str, outcome: Outcome, before: dict[str, float],
               after: dict[str, float]) -> str:
    """Generated from the numbers; contains no claim beyond the posterior movement."""
    up = max(after, key=lambda m: after[m] - before[m])
    down = min(after, key=lambda m: after[m] - before[m])
    return (f"{name} = {outcome.value:.3f} [{outcome.ci_low:.3f}, {outcome.ci_high:.3f}]; "
            f"largest rise: {up} {before[up]:.2f}->{after[up]:.2f}; "
            f"largest fall: {down} {before[down]:.2f}->{after[down]:.2f}")


def run_investigation(site: Site, where: Slice, config: EngineConfig | None = None, *,
                      withheld: tuple[str, ...] = (), ledger_path: Path | None = None,
                      policy: Policy = Policy.GAIN_PER_COST) -> Investigation:
    """Investigate why ``where`` fails, using only the ``Site`` interface.

    An experiment that raises is recorded with status ``failed`` and removed from the menu; the
    investigation then continues with the remaining experiments.
    """
    cfg = config or EngineConfig()
    bench = Workbench(site, where, cfg.learner, cfg.seed)
    observations = bench.observe()
    simulated = simulate_outcomes(site, where, cfg.learner, worlds=cfg.worlds,
                                  candidates=cfg.candidates, seed=cfg.seed,
                                  nuisance=cfg.nuisance)
    model = EvidenceModel(simulated, OUTCOMES, cfg.evidence)
    dataset, code = data_version(site.data), code_version()
    inv_id = digest({"data": dataset, "code": code, "slice": where.describe(),
                     "config": asdict(cfg), "withheld": withheld, "policy": policy})[:16]
    ledger = Ledger(ledger_path)
    unavailable: list[str] = list(withheld)
    outcomes: dict[str, tuple[Outcome, float]] = {}

    def record(name: str, seq: int, before: dict[str, float], after: dict[str, float],
               bits: dict[str, float], failure: str | None, seconds: float) -> None:
        spec = EXPERIMENTS[name]
        out = outcomes[name][0] if name in outcomes else None
        ledger.append(ExperimentRecord(
            experiment_id=digest({"inv": inv_id, "exp": name, "seq": seq})[:16],
            investigation_id=inv_id, sequence=seq, experiment=name,
            hypotheses_tested=[str(m) for m, h in HYPOTHESES.items() if name in h.predictions],
            intervention=spec.intervention, control=spec.control, dataset_version=dataset,
            learner=cfg.learner.to_dict(), seed=cfg.seed, code_version=code,
            status="failed" if failure else "completed",
            outcome=out.value if out else None, ci_low=out.ci_low if out else None,
            ci_high=out.ci_high if out else None, n=out.n if out else 0,
            detail=out.detail if out else {}, expected_bits=bits, posterior_before=before,
            posterior_after=after, hypothesis_status=_statuses(after, cfg.planner),
            interpretation=failure or (_interpret(name, out, before, after) if out else ""),
            cost=spec.cost, model_fits=out.model_fits if out else 0, seconds=seconds))

    class _Failed(Exception):
        pass

    failures: list[tuple[str, str]] = []

    def execute(name: str) -> float:
        if name in outcomes:  # replayed after a failure elsewhere changed the menu
            return to_scale(name, outcomes[name][0].value)
        start = time.perf_counter()
        try:
            result = EXPERIMENTS[name].run(bench)
        except Exception as exc:  # recorded, never swallowed silently
            failures.append((name, f"{type(exc).__name__}: {exc}"))
            raise _Failed from exc
        outcomes[name] = (result, time.perf_counter() - start)
        return to_scale(name, result.value)

    while True:
        menu = {n: s.cost for n, s in EXPERIMENTS.items() if n not in unavailable}
        try:
            conclusion = investigate(model, observations, menu, execute, cfg.planner, policy,
                                     tuple(unavailable), cfg.seed)
            break
        except _Failed:
            unavailable.append(failures[-1][0])

    prior = {str(m): float(p) for m, p in
             zip(model.mechanisms, _exp(model, observations), strict=True)}
    seq = 0
    for name, why in failures:
        record(name, seq, prior, prior, {}, why, 0.0)
        seq += 1
    before = prior
    for step in conclusion.steps:
        record(step.experiment, seq, before, step.posterior, step.expected_bits, None,
               outcomes[step.experiment][1])
        before = step.posterior
        seq += 1
    return Investigation(inv_id, where, observations, conclusion, ledger, bench.suspect_feature)


def _exp(model: EvidenceModel, observations: dict[str, float]) -> list[float]:
    import numpy as np
    return [float(p) for p in np.exp(model.log_posterior(observations))]


def summarise(inv: Investigation) -> str:
    """Plain-text conclusion that separates what was shown from what was not."""
    c = inv.conclusion
    lines = [f"Slice: {inv.where.describe()}", f"Verdict: {c.verdict}",
             f"Cost spent: {c.spent:g}", "Posterior:"]
    lines += [f"  {p:6.3f}  {m}" for m, p in sorted(c.posterior.items(), key=lambda t: -t[1])]
    if len(c.credible_set) > 1:
        lines.append("Still compatible: " + ", ".join(c.credible_set))
    for name, bits in sorted(c.withheld_bits.items(), key=lambda t: -t[1]):
        lines.append(f"Unavailable experiment {name} would yield about {bits:.2f} bits")
    if c.verdict == "supported" and c.leading is not Mechanism.UNMODELLED:
        lines.append(f"Claim: {HYPOTHESES[c.leading].claim}")
        lines.append("Conditional on the listed hypotheses and the simulated outcome models.")
    return "\n".join(lines)
