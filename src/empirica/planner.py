"""Sequential experiment selection and the stopping rule."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import combinations

import numpy as np

from empirica.experiments import OBSERVATIONS
from empirica.hypotheses import Mechanism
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
    UNMODELLED = "outside_hypothesis_space"
    EXHAUSTED = "unresolved_not_identifiable_with_available_experiments"
    BUDGET = "unresolved_budget_exhausted"


@dataclass(frozen=True)
class PlannerConfig:
    budget: float = 16.0
    support_threshold: float = 0.90
    reject_threshold: float = 0.02
    exhausted_bits: float = 0.10
    draws: int = 128
    set_tolerance: float = 0.10
    min_bayes_factor: float = 10.0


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
    posterior: dict[Mechanism, float]
    credible_set: tuple[Mechanism, ...]
    rejected: tuple[Mechanism, ...]
    steps: tuple[Step, ...]
    spent: float
    remaining_bits: float
    withheld_bits: dict[str, float] = field(default_factory=dict)

    @property
    def leading(self) -> Mechanism:
        return max(self.posterior, key=lambda m: self.posterior[m])


def credible_set(posterior: dict[Mechanism, float], level: float) -> tuple[Mechanism, ...]:
    """Smallest set of mechanisms whose total posterior reaches ``level``."""
    out: list[Mechanism] = []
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
                config: PlannerConfig | None = None, policy: Policy = Policy.BUDGETED_SET,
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

    def conclude(verdict: Verdict, log_post: np.ndarray, bits: float) -> Conclusion:
        post = {m: float(p) for m, p in zip(model.mechanisms, np.exp(log_post), strict=True)}
        return Conclusion(
            verdict, post, credible_set(post, cfg.support_threshold),
            tuple(m for m, p in post.items() if p < cfg.reject_threshold), tuple(steps), spent,
            bits,
            {w: model.information_gain((w,), seen, draws=cfg.draws, seed=seed) for w in withheld}
            if verdict in (Verdict.EXHAUSTED, Verdict.BUDGET) else {})

    while True:
        log_post = model.log_posterior(seen)
        best = int(np.argmax(log_post))
        confident = bool(np.exp(log_post[best]) >= cfg.support_threshold)
        decided = confident and shown_by_intervention(model, seen, best, cfg.min_bayes_factor)
        view = model.without_observational_prior() if confident and not decided else model
        affordable = {n: c for n, c in left.items() if spent + c <= cfg.budget + 1e-9}
        if policy is Policy.EXHAUSTIVE:
            affordable, decided = left, decided and not left
        if policy is Policy.OBSERVE_ONLY:
            affordable = {}
        if decided:
            name = model.mechanisms[best]
            verdict = Verdict.UNMODELLED if name is Mechanism.UNMODELLED else Verdict.SUPPORTED
            return conclude(verdict, log_post, 0.0)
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
        seen[pick] = execute(pick)
        spent += left.pop(pick)
        after = np.exp(model.log_posterior(seen))
        steps.append(Step(pick, menu[pick], seen[pick], gains, joint,
                          {str(m): float(p) for m, p in
                           zip(model.mechanisms, after, strict=True)}))
