"""Live investigation of one slice: simulate twins, plan, execute, record, conclude.

An investigation is a deterministic function of the data, the configuration and the measurements
supplied so far. That makes it resumable: a site may raise
:class:`~empirica.experiments.MeasurementRequired`, the caller collects the measurements (which may
take days), and running the investigation again with a saved :class:`Checkpoint` replays instantly
to the same point and continues.
"""

from __future__ import annotations

import io
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from empirica.experiments import (
    EXPERIMENTS,
    MeasurementRejected,
    MeasurementRequired,
    Outcome,
    Workbench,
    to_scale,
)
from empirica.hypotheses import HYPOTHESES, MODELLED, Cause, Compound, Mechanism
from empirica.inference import EvidenceConfig, EvidenceModel
from empirica.learner import Learner, LearnerConfig
from empirica.ledger import ExperimentRecord, Ledger, code_version, data_version, digest
from empirica.planner import (
    DEFAULT_POLICY,
    Conclusion,
    PlannerConfig,
    Policy,
    Verdict,
    investigate,
)
from empirica.twin import OUTCOMES, NuisancePrior, compound_candidates, simulate_outcomes
from empirica.types import FloatArray, Site, Slice


@dataclass(frozen=True)
class EngineConfig:
    worlds: int = 16
    candidates: int = 64
    seed: int = 0
    learner: Learner = field(default_factory=LearnerConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    nuisance: NuisancePrior = field(default_factory=NuisancePrior)
    policy: Policy = DEFAULT_POLICY
    compounds: bool = True
    # Relative prior weight of a compound against a single mechanism.
    compound_weight: float = 0.2
    # Optional weights for the single mechanisms, e.g. learned from past investigations.
    prior: tuple[float, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {k: v for k, v in asdict(self).items() if k != "learner"}
        return {**out, "learner": self.learner.to_dict()}


@dataclass
class Checkpoint:
    """Everything expensive or irreplaceable: simulations and experiment outcomes."""

    simulated: dict[str, FloatArray] = field(default_factory=dict)
    outcomes: dict[str, tuple[Outcome, float]] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)

    def dumps(self) -> bytes:
        """Serialise without pickling."""
        buffer = io.BytesIO()
        meta = {"outcomes": {k: [asdict(o), s] for k, (o, s) in self.outcomes.items()},
                "failures": self.failures}
        arrays: dict[str, Any] = {f"sim:{k}": v for k, v in self.simulated.items()}
        np.savez_compressed(buffer, meta=np.array(json.dumps(meta)), **arrays)
        return buffer.getvalue()

    @classmethod
    def loads(cls, payload: bytes) -> Checkpoint:
        with np.load(io.BytesIO(payload), allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            return cls({k[4:]: z[k] for k in z.files if k.startswith("sim:")},
                       {k: (Outcome(**o), s) for k, (o, s) in meta["outcomes"].items()},
                       dict(meta["failures"]))


@dataclass(frozen=True)
class Investigation:
    investigation_id: str
    where: Slice
    observations: dict[str, float]
    conclusion: Conclusion
    ledger: Ledger
    suspect_feature: int
    stages: int = 1
    model: EvidenceModel | None = None


def _statuses(posterior: dict[str, float], cfg: PlannerConfig) -> dict[str, str]:
    """Belief labels only. "supported" is reserved for the final verdict."""
    def label(p: float) -> str:
        if p >= cfg.support_threshold:
            return "favoured"
        return "rejected" if p < cfg.reject_threshold else "unresolved"
    return {m: label(p) for m, p in posterior.items()}


def _interpret(name: str, outcome: Outcome, before: dict[str, float],
               after: dict[str, float]) -> str:
    """Generated from the numbers; contains no claim beyond the posterior movement."""
    up = max(after, key=lambda m: after[m] - before.get(m, 0.0))
    down = min(after, key=lambda m: after[m] - before.get(m, 0.0))
    return (f"{name} = {outcome.value:.3f} [{outcome.ci_low:.3f}, {outcome.ci_high:.3f}]; "
            f"largest rise: {up} {before.get(up, 0.0):.2f}->{after[up]:.2f}; "
            f"largest fall: {down} {before.get(down, 0.0):.2f}->{after[down]:.2f}")


class _Failed(Exception):
    pass


Progress = Callable[[str, int, int], None]


def second_stage(model: EvidenceModel, seen: Mapping[str, float]) -> tuple[Compound, ...]:
    """Compound causes to simulate after a ``NO_FIT`` verdict."""
    singles = [m for m in model.mechanisms if isinstance(m, Mechanism)]
    ll = model.interventional_loglik(dict(seen))
    ranking = [singles[i] for i in np.argsort(ll)[::-1]]
    return compound_candidates(ranking)


def combined_prior(cfg: EngineConfig, pairs: int) -> FloatArray:
    single = np.array(cfg.prior if cfg.prior else np.ones(len(MODELLED)), dtype=float)
    return np.concatenate([single / single.mean(), np.full(pairs, cfg.compound_weight)])


def run_investigation(site: Site, where: Slice, config: EngineConfig | None = None, *,
                      withheld: tuple[str, ...] = (), ledger_path: Path | None = None,
                      checkpoint: Checkpoint | None = None, workers: int = 1,
                      progress: Progress | None = None,
                      on_step: Callable[[ExperimentRecord], None] | None = None,
                      save: Callable[[Checkpoint], None] | None = None) -> Investigation:
    """Investigate why ``where`` fails, using only the ``Site`` interface.

    An experiment that raises is recorded with status ``failed`` and removed from the menu; the
    investigation continues without it. ``MeasurementRequired`` and ``MeasurementRejected`` are not
    failures: they propagate to the caller after ``save`` has been given the
    checkpoint to resume from.

    If no single mechanism can produce the data, compound causes are simulated and the
    investigation continues with the remaining budget.
    """
    cfg = config or EngineConfig()
    state = checkpoint or Checkpoint()
    tell = progress or (lambda stage, done, total: None)
    bench = Workbench(site, where, cfg.learner, cfg.seed)
    observations = bench.observe()
    dataset, code = data_version(site.data), code_version()
    inv_id = digest({"data": dataset, "code": code, "slice": where.describe(),
                     "config": cfg.to_dict(), "withheld": withheld})[:16]

    def simulations(causes: Sequence[Cause], stage: str) -> FloatArray:
        missing = [c for c in causes if str(c) not in state.simulated]
        if missing:
            fresh = simulate_outcomes(
                site, where, cfg.learner, worlds=cfg.worlds, candidates=cfg.candidates,
                seed=cfg.seed, nuisance=cfg.nuisance, mechanisms=missing, workers=workers,
                progress=lambda done, total: tell(stage, done, total))
            state.simulated.update({str(c): f for c, f in zip(missing, fresh, strict=True)})
            if save:
                save(state)
        return np.stack([state.simulated[str(c)] for c in causes])

    def execute(name: str) -> float:
        if name not in state.outcomes:
            tell(f"running {name}", 0, 1)
            start = time.perf_counter()
            try:
                result = EXPERIMENTS[name].run(bench)
            except (MeasurementRequired, MeasurementRejected):
                if save:
                    save(state)
                raise
            except Exception as exc:  # recorded, never swallowed silently
                state.failures[name] = f"{type(exc).__name__}: {exc}"
                raise _Failed from exc
            state.outcomes[name] = (result, time.perf_counter() - start)
            if save:
                save(state)
        return to_scale(name, state.outcomes[name][0].value)

    def conclude(model: EvidenceModel, seen: Mapping[str, float], used: set[str],
                 budget: float) -> Conclusion:
        while True:
            off = (*withheld, *state.failures)
            menu = {n: s.cost for n, s in EXPERIMENTS.items() if n not in off and n not in used}
            try:
                return investigate(model, seen, menu, execute,
                                   replace(cfg.planner, budget=budget), cfg.policy,
                                   tuple(dict.fromkeys(off)), cfg.seed)
            except _Failed:
                continue

    model = EvidenceModel(simulations(MODELLED, "simulating single causes"), OUTCOMES,
                          cfg.evidence, prior=combined_prior(cfg, 0))
    first = conclude(model, observations, set(), cfg.planner.budget)
    stages = [(model, first)]
    if cfg.compounds and first.verdict is Verdict.NO_FIT:
        seen = {**observations, **{s.experiment: s.outcome for s in first.steps}}
        pairs = second_stage(model, seen)
        if pairs:
            causes: tuple[Cause, ...] = (*MODELLED, *pairs)
            model = EvidenceModel(simulations(causes, "simulating compound causes"), OUTCOMES,
                                  cfg.evidence, causes, combined_prior(cfg, len(pairs)))
            second = conclude(model, seen, {s.experiment for s in first.steps},
                              cfg.planner.budget - first.spent)
            stages.append((model, second))

    ledger = Ledger(ledger_path)
    sequence = 0

    def record(name: str, before: dict[str, float], after: dict[str, float],
               bits: dict[str, float], failure: str | None) -> None:
        nonlocal sequence
        spec = EXPERIMENTS[name]
        out, seconds = state.outcomes.get(name, (None, 0.0))
        entry = ExperimentRecord(
            experiment_id=digest({"inv": inv_id, "exp": name, "seq": sequence})[:16],
            investigation_id=inv_id, sequence=sequence, experiment=name,
            hypotheses_tested=[str(m) for m, h in HYPOTHESES.items() if name in h.predictions],
            intervention=spec.intervention, control=spec.control, dataset_version=dataset,
            learner=cfg.learner.to_dict(), seed=cfg.seed, code_version=code,
            status="failed" if failure else "completed",
            outcome=out.value if out else None, ci_low=out.ci_low if out else None,
            ci_high=out.ci_high if out else None, n=out.n if out else 0,
            detail=out.detail if out else {}, expected_bits=bits, posterior_before=before,
            posterior_after=after, hypothesis_status=_statuses(after, cfg.planner),
            interpretation=failure or (_interpret(name, out, before, after) if out else ""),
            cost=spec.cost, model_fits=out.model_fits if out else 0, seconds=seconds)
        ledger.append(entry)
        if on_step:
            on_step(entry)
        sequence += 1

    prior = {str(m): float(p) for m, p in zip(
        stages[0][0].mechanisms, np.exp(stages[0][0].log_posterior(observations)), strict=True)}
    for name, why in state.failures.items():
        record(name, prior, prior, {}, why)
    before = prior
    for _, stage in stages:
        for step in stage.steps:
            record(step.experiment, before, step.posterior, step.expected_bits, None)
            before = step.posterior
    final_model, final = stages[-1]
    if len(stages) > 1:
        final = replace(final, steps=(*first.steps, *final.steps),
                        spent=first.spent + final.spent)
    return Investigation(inv_id, where, observations, final, ledger, bench.suspect_feature,
                         len(stages), final_model)


REASONS: dict[Verdict, str] = {
    Verdict.SUPPORTED: "The experiments support one cause over every listed alternative.",
    Verdict.EXHAUSTED: "The experiments available here cannot separate the remaining causes.",
    Verdict.BUDGET: "The budget ran out while an informative experiment was still unaffordable.",
    Verdict.NO_FIT: ("No listed cause reproduces what the experiments showed. Either the cause is "
                     "not on the list, or the simulator does not fit this dataset."),
}


def claim(cause: Cause) -> str:
    """Plain statement of what a cause asserts."""
    if isinstance(cause, Compound):
        return " Also: ".join(HYPOTHESES[p].claim for p in cause.parts)
    return HYPOTHESES[cause].claim if cause in HYPOTHESES else "None of the listed causes."


def summarise(inv: Investigation, names: Sequence[str] | None = None) -> str:
    """Plain-text conclusion that separates what was shown from what was not."""
    c = inv.conclusion
    lines = [f"Slice: {inv.where.describe(names)}", f"Verdict: {c.verdict}", REASONS[c.verdict],
             f"Cost spent: {c.spent:g}", "Posterior:"]
    lines += [f"  {p:6.3f}  {m}" for m, p in sorted(c.posterior.items(), key=lambda t: -t[1])]
    if c.verdict is Verdict.SUPPORTED:
        lines.append(f"Claim: {claim(c.leading)}")
        lines.append("Conditional on the listed hypotheses and the simulated outcome models.")
    else:
        lines.append("Still compatible: " + ", ".join(str(m) for m in c.credible_set))
        for rival, tests in c.missing_tests.items():
            lines.append(f"Not separated from {rival}: would need {' or '.join(tests)}")
    return "\n".join(lines)


