# Technical report: EMPIRICA v0.2

## Summary

A failing slice can have several causes that look alike. EMPIRICA v0.2 builds simulated copies of
the user's data with each candidate fault installed, runs the same experiments on the copies and
on the real system, and uses the comparison to choose experiments and update beliefs. It stops with
a cause, or with a stated reason for not naming one.

Results on seeds that were not used for development:

| | Synthetic (136 cases) | Real census rows (65 cases) |
|---|---|---|
| Cause identified, when identifiable | **59%** (52–65%) | **32%** (10–55%) |
| Wrong cause, when identifiable | 8% | 10% |
| Declined, when the needed experiment was withheld | 72% | 55% |
| False claims, all graded cases | 12% | 18% |
| Cost (running everything ≈ 26–27) | 10.0 | 12.1 |

What the evidence supports, and what it does not:

- **Supported:** it makes far fewer false claims than methods that always answer (12% against
  39–56% synthetic; 18% against 55–74% real rows), at under half the cost of running everything.
- **Not supported: better accuracy.** A random forest on the same simulated copies, allowed to
  decline, is about as good at the same false-claim rate (real rows: 30% identified against 32%,
  both at 18%). It has to run every experiment. *The engine's advantage is cost, not accuracy.*
- **Not supported: that diagnosis is needed for repair.** Trying every repair and keeping the best
  verified one improved the failing slice more than repairing from the diagnosis.
- **Development results were optimistic:** 70% identified and no false claims on three seeds.

Case counts exclude the known blind spot. Full tables: [synthetic](../benchmarks/results/synthetic.md),
[real rows](../benchmarks/results/real_rows.md).

## 1. Problem

Given training data, labelled deployment data, a learner and a slice *S* with elevated error, name
which mechanism *h* explains the error. Available experiments *e* have cost *c(e)*; the budget is
*B*. Some experiments may be unavailable. "Cannot tell" is a valid answer.

Seven mechanisms are modelled (see the [charter](RESEARCH_CHARTER.md)) plus "none of the above".
Nine experiments cost 28 units in total: train hold-out (1), bootstrap refit as placebo (1),
feature ablation (1), larger model (1.5), pruning suspect labels (1.5), refit on deployment rows
(2), label audit (6), feature re-measurement (6), new data collection (8). Costs are assumptions:
about one unit per model fit, and more for work that needs people.

## 2. Algorithm

**Twins.** For each mechanism, draw 64 candidate worlds. Each resamples observed covariates, draws
labels from models fitted to the data (one outside the slice, local ones inside), adds background
imperfections, and installs the fault at random severity. Keep 16 by two tests:

1. *It reproduces the failure.* Rank by distance to the observed slice error, slice frequency and
   association drift.
2. *But-for.* The same world without the fault must have at least 5 points less slice error.

Run every experiment in every kept world. This gives a matrix of joint outcomes per mechanism.

**Outcome model.** Per mechanism, outcomes follow a multivariate Student-t (6 degrees of freedom)
with that mechanism's mean, shrunken variances and a correlation matrix pooled over mechanisms.
"None of the above" is a diffuse version centred on the average. With passive observations *o* and
experiment outcomes *x*:

    posterior(h) ∝ prior(h) · p(o | h)^0.25 · p(x | o, h)

Raising *p(o | h)* to 0.25 discounts association. *o* still informs what each experiment should
show. The joint model matters because outcomes share a dataset and a control model.

**Choosing.** For every affordable set of experiments, estimate the mutual information between
mechanism and joint outcome. Among sets within 10% of the best, take the cheapest; run its member
with the best information per cost; update; repeat.

**Stopping.** Name a cause only if its posterior is at least 0.90 *and* experiments alone favour it
at least 10:1 over every rival. Otherwise let *J* be the information in the joint outcome of all
experiments still available, ignoring budget.

> **Proposition.** Under the outcome model, no adaptive plan over the remaining experiments can
> gain more than *J* bits in expectation.
>
> *Proof.* A plan's transcript is a function of the joint outcome vector and randomness independent
> of the mechanism. The data-processing inequality gives the result. ∎

So *J* < 0.10 justifies "not identifiable with these experiments", and a larger *J* with nothing
affordable means "budget exhausted". Looking at experiments one at a time cannot justify the first
statement, since two can be decisive together and useless apart (tested). The bound is standard
information theory; *J* is a Monte Carlo estimate; and everything is conditional on the twins.

**Cost.** With *H* mechanisms, *M* candidates, *R* kept, *F* fits per world and *k* experiments:
O(*H*(*M* + *RF*)) model fits, about 100 s on one core here, and up to 2^*k* set evaluations per
decision, which limits *k* to about 12.

## 3. Assumptions and how each fails

| Assumption | If violated |
|---|---|
| The true cause is on the list | Should become "none of the above". In practice this almost never happened (section 5) |
| One cause per slice | One component is named, or the engine declines |
| Twins resemble reality | Overconfidence. Residual SD was 1.05 on synthetic data but **1.80 on real rows** |
| The slice is the right region | Investigates something else. Overlap above one half: 92% synthetic, 47% real rows |
| Deployment labels are correct | Blind spot: read as concept change |
| Annotators and re-measurement are about 97% right | Both costly tests lose their force |
| Outcomes are roughly elliptical | Mixtures of fault variants are smoothed together |

## 4. Protocol

Settings and seeds were [committed](../benchmarks/PROTOCOL.md) before any test case was generated;
deviations are listed there. Discovery, experiments, verification and final evaluation use separate
data. Policies are replayed on identical cached evidence. An unidentifiable case counts as correct
only if the engine declines *and* keeps the truth in its credible set; naming the true cause there
is an overclaim. Confidence intervals resample seeds. There are only 8 and 5 seeds, so they are
rough. All baselines are ours; no third-party tool was run.

## 5. Results

**Planning.** Compared with running everything using the same inference, planning cut cost from 26.6
to 10.0 while identification went from 65% to 59%. Cheapest-first and random order did worse (40%
and 48%). **Set planning did not beat greedy information per cost** (59% against 57%, nearly equal
at each budget). Plain greedy information was at least as good (62%, 7% false claims, cost 11.8).
The set planner solves a constructed budget trap in the tests, but this benchmark rarely contains
one. Its extra complexity is not yet earned.

**Ablations.** Differences are mostly within noise.

- Requiring interventional evidence cut false claims from 18% to 12% and identification from 65% to
  59%: a trade, not a free gain.
- Treating experiments as independent did *not* hurt identification (64%), but it declined
  correctly less often (56% against 72%).
- Dropping "none of the above" made no measurable difference. **As built, it does not work**: the
  open-set fault was never identified as such in 13 cases.

**Where it goes wrong.** 12 of 16 synthetic false claims confuse the two members of a designed pair
(corrupted labels or concept change; replaced feature or concept change). In all four full-menu
cases of this kind the engine stopped after spending 5 units or less, *without buying the 6-unit
measurement that would have settled it*. Noisy slices (`intrinsic`) were never confirmed as such:
always declined. Insufficient capacity was confirmed once in eight.

**Calibration.** Calibration error was 0.12 on synthetic cases and 0.28 on real rows, against 0.11
and 0.03 for the forest. Probabilities on real data should not be taken at face value.

**Repair** (mean change in true-slice error, sealed data):

| Repair chosen by | Synthetic | Harmful | Real rows | Harmful |
|---|---|---|---|---|
| EMPIRICA diagnosis, verified | −10.0 pts | 0 of 43 | −2.1 pts | 0 of 7 |
| Always refit on deployment rows, verified | −11.4 pts | 2 of 59 | −5.4 pts | 1 of 19 |
| Try all four, keep best if verified | −12.2 pts | 1 of 68 | −5.8 pts | 2 of 28 |
| Try all four, no verifier | −14.1 pts | 16 of 112 | −7.3 pts | 11 of 50 |

The verifier works: it removed nearly all harmful repairs. Diagnosis is not the best route to
accuracy when labelled deployment data is plentiful. Its remaining value is knowing what to fix
upstream, which this benchmark does not score.

**Discovery** (120 synthetic cases):

| Method | Region recovered (overlap > ½) | Precision | Recall | Alarms when error is uniform |
|---|---|---|---|---|
| v0.2 | 96% | 0.94 | 0.89 | 3% |
| v0.1 scanner | 98% | 0.94 | 0.95 | 2% |
| Depth-2 error tree | 88% | 0.90 | 0.96 | 100% |
| SliceLine score (reimplemented) | 100% | 0.98 | 0.90 | 100% |

v0.2 is **not** a better finder. It adds a severity estimate and error control that remain valid
after searching. The tree and the score have no significance test, hence the last column.

## 6. Is the benchmark sound?

- With every experiment available, a classifier trained on benchmark truth recovers the mechanism
  99% of the time, so the identifiable cases really are identifiable.
- Without the decisive measurement, the same approach separates replaced-feature from concept-change
  cases 52.5% of the time (chance is 50%), as designed.
- For corrupted-label against concept-change cases it reaches **62.5%, not 50%**. This is a flaw in
  the generator: a weak proxy feature tracks the *true* label in training, which leaves a faint
  clue. It does not justify a claim at 90% confidence, so the grading stands, but these cases are
  only *nearly* equivalent. (400 fresh cases per pair, `scripts/check_equivalence.py`.)
- The engine and generator share an author and broad fault concepts. Real rows weaken that
  advantage, and performance dropped accordingly. Independent fault designs are needed.

## 7. What the contribution is

Not new: information gain per cost, simulation-based model discrimination, matching simulations to
data, and the stopping bound. See [RELATED_WORK](RELATED_WORK.md).

The contribution is their combination for a problem where we found no equivalent system: **diagnosing
trained-model failures by running identical experiment code on the real system and on copies of the
user's own data that must reproduce the failure and pass a but-for test**, plus a benchmark that
grades declining to answer. On present evidence this is a promising, cheaper route to cautious
diagnosis. It is not an accuracy advance.

## 8. Open questions

1. Can twins be made realistic on real data, or can their misfit be measured and used to widen the
   posterior?
2. How should "none of the above" be modelled so that it wins when it should?
3. When does knowing the cause beat trying every repair? Probably when deployment labels are scarce
   or the upstream process keeps producing bad data. Neither is tested.
4. How should compound causes be represented without simulating every combination?
