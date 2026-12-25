"""Sequential experiment selection and the stopping rule."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import combinations

import numpy as np

from empirica.experiments import OBSERVATIONS
from empirica.hypotheses import Cause
from empirica.inference import EvidenceModel, entropy_bits


class Policy(StrEnum):
    BUDGETED_SET = "budgeted_set"
    GAIN_PER_COST = "gain_per_cost"
    GAIN = "gain"
    CHEAPEST = "cheapest_first"
    RANDOM = "random"
    EXHAUSTIVE = "run_everything"
    OBSERVE_ONLY = "observe_only"


class Verdict(StrEnum):
    SUPPORTED = "supported"
    NO_FIT = "unresolved_no_listed_cause_fits"
    EXHAUSTED = "unresolved_not_identifiable_with_available_experiments"
    BUDGET = "unresolved_budget_exhausted"


DEFAULT_POLICY = Policy.GAIN


@dataclass(frozen=True)
class PlannerConfig:
    budget: float = 20.0
    support_threshold: float = 0.90
    reject_threshold: float = 0.02
    exhausted_bits: float = 0.10
    draws: int = 128
    set_tolerance: float = 0.10
    min_bayes_factor: float = 10.0
    decisive_separation: float = 3.0
    adequacy_level: float = 0.05


@dataclass(frozen=True)
class Step:
    experiment: str
    cost: float
    outcome: float
    expected_bits: dict[str, float]
    remaining_bits: float
    posterior: dict[str, float]


@dataclass(frozen=True)
class Conclusion:
    verdict: Verdict
    posterior: dict[Cause, float]
    credible_set: tuple[Cause, ...]
    rejected: tuple[Cause, ...]
    steps: tuple[Step, ...]
    spent: float
    remaining_bits: float
    withheld_bits: dict[str, float] = field(default_factory=dict)
    # Rivals not separated from the leader, with the decisive tests that were not run.
    missing_tests: dict[Cause, tuple[str, ...]] = field(default_factory=dict)
    adequacy: dict[Cause, float] = field(default_factory=dict)

    @property
    def leading(self) -> Cause:
        return max(self.posterior, key=lambda m: self.posterior[m])


def credible_set(posterior: dict[Cause, float], level: float) -> tuple[Cause, ...]:
    """Smallest set of mechanisms whose total posterior reaches ``level``."""
    out: list[Cause] = []
    total = 0.0
    for m in sorted(posterior, key=lambda k: -posterior[k]):
        out.append(m)
        total += posterior[m]
        if total >= level:
            break
    return tuple(out)


def shown_by_intervention(model: EvidenceModel, seen: dict[str, float], best: int,
                          min_bayes_factor: float) -> bool:
    """True if experiments alone favour mechanism ``best`` over every other mechanism."""
    if not set(seen) - set(OBSERVATIONS):
        return False
    ll = model.interventional_loglik(seen)
    return bool(ll[best] - np.delete(ll, best).max() >= np.log(min_bayes_factor))


def untested_rivals(model: EvidenceModel, seen: Mapping[str, float], best: int,
                    catalogue: Iterable[str], threshold: float) -> dict[Cause, list[str]]:
    """Rivals for which a decisive test exists but none has been run.

    An experiment is decisive for a pair of mechanisms if their predicted outcomes lie at least
    ``threshold`` standard deviations apart. If the catalogue holds such a test for the leader
    against a rival and none has been run, indirect evidence is not accepted in its place: it
    depends on fine details of the simulator, while a decisive test does not.
    """
    if best >= len(model.mechanisms) - 1:
        return {}
    tests = {e: model.separation(e)[best] for e in catalogue}
    out: dict[Cause, list[str]] = {}
    for r, rival in enumerate(model.mechanisms[:-1]):
        decisive = [e for e, sep in tests.items() if sep[r] >= threshold]
        if r != best and decisive and not any(e in seen for e in decisive):
            out[rival] = decisive
    return out


def affordable_sets(menu: Mapping[str, float], budget: float) -> list[tuple[str, ...]]:
    """Every non-empty set of experiments whose total cost fits the budget."""
    names = sorted(menu)
    return [c for k in range(1, len(names) + 1) for c in combinations(names, k)
            if sum(menu[n] for n in c) <= budget + 1e-9]


def next_from_best_set(model: EvidenceModel, seen: dict[str, float], menu: Mapping[str, float],
                       budget: float, cfg: PlannerConfig, seed: int
                       ) -> tuple[str, dict[str, float]]:
    """Open-loop-feedback choice of the next experiment.

    1. Score every affordable set by the mutual information of its joint outcome.
    2. Among sets within ``set_tolerance`` of the best score, keep the cheapest.
    3. Run the member with the highest individual gain per unit cost, then re-plan.

    Greedy gain-per-cost can fritter the budget on cheap experiments until the decisive one is
    unaffordable. Planning over sets reserves the budget for it. Exact enumeration costs
    O(2^k) evaluations for k experiments, which is fine for the menus here (k = 8).
    """
    sets = affordable_sets(menu, budget)
    gains = model.gain_table(sets, seen, draws=cfg.draws, seed=seed)
    target = (1 - cfg.set_tolerance) * max(gains)
    single = {s[0]: g for s, g in zip(sets, gains, strict=True) if len(s) == 1}
    chosen = min((s for s, g in zip(sets, gains, strict=True) if g >= target),
                 key=lambda s: (sum(menu[n] for n in s), s))
    return max(chosen, key=lambda n: single[n] / menu[n]), single


def investigate(model: EvidenceModel, observations: Mapping[str, float],
                menu: Mapping[str, float], execute: Callable[[str], float],
                config: PlannerConfig | None = None, policy: Policy = DEFAULT_POLICY,
                withheld: tuple[str, ...] = (), seed: int = 0) -> Conclusion:
    """Run experiments until a mechanism is supported or a reason to stop is established.

    ``menu`` maps available experiments to cost, and ``execute`` returns an outcome on the
    modelling scale. ``withheld`` names experiments that exist but cannot be run here; they are
    never executed, only scored, to tell the user what would settle an unresolved case.

    Stopping. Let J be the mutual information between mechanism and the *joint* outcome of every
    experiment still on the menu, ignoring budget. For any adaptive plan over that menu the
    transcript is a function of the joint outcome (and of independent randomness), so by data
    processing no plan can be expected to gain more than J bits. When J is below
    ``exhausted_bits`` the investigation stops as not identifiable; if J is larger but nothing is
    affordable, it stops for budget. Single-experiment gains cannot justify the first claim,
    because experiments can be informative together while each is uninformative alone.
    """
    cfg = config or PlannerConfig()
    rng = np.random.default_rng(seed)
    seen, left, spent = dict(observations), dict(menu), 0.0
    steps: list[Step] = []

    nothing_fits = False
    rivals: dict[Cause, list[str]] = {}

    def conclude(verdict: Verdict, log_post: np.ndarray, bits: float) -> Conclusion:
        post = {m: float(p) for m, p in zip(model.mechanisms, np.exp(log_post), strict=True)}
        if verdict in (Verdict.EXHAUSTED, Verdict.BUDGET) and nothing_fits:
            verdict = Verdict.NO_FIT
        return Conclusion(
            verdict, post, credible_set(post, cfg.support_threshold),
            tuple(m for m, p in post.items() if p < cfg.reject_threshold), tuple(steps), spent,
            bits,
            {w: model.information_gain((w,), seen, draws=cfg.draws, seed=seed) for w in withheld}
            if verdict is not Verdict.SUPPORTED else {},
            {m: tuple(tests) for m, tests in rivals.items() if post[m] >= cfg.reject_threshold},
            {m: float(p) for m, p in
             zip(model.mechanisms, model.adequacy(seen), strict=True)})

    def run(pick: str, gains: dict[str, float], bits: float) -> None:
        nonlocal spent
        seen[pick] = execute(pick)
        spent += left.pop(pick)
        after = np.exp(model.log_posterior(seen))
        steps.append(Step(pick, menu[pick], seen[pick], gains, bits,
                          {str(m): float(p) for m, p in
                           zip(model.mechanisms, after, strict=True)}))

    catalogue = (*menu, *withheld)
    while True:
        log_post = model.log_posterior(seen)
        best = int(np.argmax(log_post))
        fits = model.adequacy(seen) >= cfg.adequacy_level
        nothing_fits = bool(set(seen) - set(OBSERVATIONS)) and not fits[:-1].any()
        confident = bool(np.exp(log_post[best]) >= cfg.support_threshold)
        shown = confident and shown_by_intervention(model, seen, best, cfg.min_bayes_factor)
        rivals = untested_rivals(model, seen, best, catalogue, cfg.decisive_separation)
        view = model.without_observational_prior() if confident and not shown else model
        affordable = {n: c for n, c in left.items() if spent + c <= cfg.budget + 1e-9}
        may_stop = policy is not Policy.EXHAUSTIVE or not left
        if policy is Policy.EXHAUSTIVE:
            affordable = left
        if policy is Policy.OBSERVE_ONLY:
            affordable = {}
        if may_stop and shown and not rivals:
            unlisted = best == len(model.mechanisms) - 1 or not fits[best]
            return conclude(Verdict.NO_FIT if unlisted else Verdict.SUPPORTED, log_post, 0.0)
        wanted = sorted({e for es in rivals.values() for e in es if e in left})
        if shown and rivals and policy not in (Policy.EXHAUSTIVE, Policy.OBSERVE_ONLY):
            reachable = [e for e in wanted if e in affordable]
            if reachable:
                pick = max(reachable, key=lambda e: (
                    sum(e in es for es in rivals.values()) / menu[e], e))
                run(pick, {}, 0.0)
                continue
            return conclude(Verdict.BUDGET if wanted else Verdict.EXHAUSTED, log_post, 0.0)
        joint = min(view.information_gain(tuple(left), seen, draws=cfg.draws, seed=seed),
                    entropy_bits(view.log_posterior(seen))) if left else 0.0
        if (policy is not Policy.EXHAUSTIVE and joint < cfg.exhausted_bits) or not left:
            return conclude(Verdict.EXHAUSTED, log_post, joint)
        if not affordable:
            return conclude(Verdict.BUDGET, log_post, joint)

        gains: dict[str, float] = {}
        if policy in (Policy.GAIN, Policy.GAIN_PER_COST):
            names = tuple(affordable)
            gains = dict(zip(names, view.gain_table([(n,) for n in names], seen,
                                                    draws=cfg.draws, seed=seed), strict=True))
        if policy is Policy.BUDGETED_SET:
            pick, gains = next_from_best_set(view, seen, left, cfg.budget - spent, cfg, seed)
        elif policy is Policy.GAIN_PER_COST:
            pick = max(gains, key=lambda n: gains[n] / affordable[n])
        elif policy is Policy.GAIN:
            pick = max(gains, key=lambda n: gains[n])
        elif policy is Policy.RANDOM:
            pick = str(rng.choice(sorted(affordable)))
        else:
            pick = min(affordable, key=lambda n: (affordable[n], n))
        run(pick, gains, joint)
