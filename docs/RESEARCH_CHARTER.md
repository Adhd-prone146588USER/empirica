# EMPIRICA Research Charter (v1)

## Thesis

Evaluation tells you *where* a model fails. Several different causes can produce the same failure,
and they need different fixes. EMPIRICA treats diagnosis as experimental science: state competing
causes, predict what each would do under intervention, run the interventions that best separate
them, and stop with a justified answer or an explicit "cannot tell".

**A plausible explanation is not a demonstrated cause.**

## Five kinds of statement, kept separate

| Kind | In the system |
|---|---|
| Observed correlation | Passive summaries; discounted, and never sufficient for support |
| Candidate explanation | A mechanism with posterior probability between the thresholds |
| Experimentally supported mechanism | Posterior ≥ 0.90 **and** interventions alone favour it at least 10:1 over every rival **and** its predictions fit **and** no untried experiment could still separate it from a rival |
| Verified intervention | A repair accepted by the verifier on untouched data |
| Unresolved uncertainty | A credible set, the reason for stopping, and what would settle it |

"Supported" is always conditional on the hypothesis list and the simulator. It is not proof.

## Falsifiable claims

1. On cases where a cause is identifiable, the engine names it substantially more often than chance
   and asserts far fewer false causes than methods that always answer.
2. When two faults imply the same data and the decisive measurement is unavailable, it declines.
3. It needs less experimental cost than running everything.
4. Repairs it proposes and accepts improve the failing slice on sealed data without material harm
   elsewhere.
5. Its stated probabilities are calibrated.

Each is tested in the [technical report](TECHNICAL_REPORT.md), including where the answer is no.

## Benchmark contract

- Deterministic in (scenario, seed). Investigator-visible data and sealed truth are separate types.
- Every fault has a documented, *measured* response to every experiment.
- Includes negative controls, pairs that are (nearly) equivalent without one measurement, compound faults, an unlisted fault, and a
  known blind spot.
- Fault shapes in the generator differ from those in the engine's simulator. A second track installs
  faults in real rows. A third uses populations and faults written by an author who had not seen how
  the engine simulates or tests them.
- A cause that cannot be identified must be *declined* to earn credit, even if a guess would be
  right.

## Mechanisms

Intrinsic difficulty (negative control), training-label corruption, under-representation, silent
feature replacement, shortcut dependence, concept change, insufficient capacity. Temporal drift is
not modelled: with one deployment snapshot it cannot be told apart from concept change, so adding
it would inflate the list without adding a distinguishable cause.

## Safeguards

- Search, confirmation/experiment, verification and final data never mix.
- Every experiment is logged with hypothesis, intervention, control, seed, data and code hashes,
  including failed ones and ones that contradict the conclusion.
- Repairs are rejected for harming audited groups, calibration or robustness.
- Thresholds are fixed on development seeds before test seeds are generated
  (`benchmarks/PROTOCOL.md`).
