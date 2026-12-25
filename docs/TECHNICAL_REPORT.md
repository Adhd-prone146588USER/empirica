# Technical report: EMPIRICA v1

## Summary

A failing slice can have several causes that look alike. EMPIRICA builds simulated copies of the
user's data with each candidate fault installed, runs the same experiments on the copies and on the
real data, and uses the comparison to choose experiments and update beliefs. It names a cause or
says why it cannot.

Results on test cases created after the [protocol](../benchmarks/PROTOCOL.md) was fixed:

| | Faults designed separately | Real census rows (Adult) | Original faults, new seeds |
|---|---|---|---|
| Graded cases | 73 | 65 | 68 |
| Cause named, when identifiable | 40% (32-50%) | 28% (25-32%) | 75% (60-90%) |
| **False claims, share of all cases** | **1%** (0-4%) | **20%** (12-29%) | **0%** of 68 |
| False claims with the v0.2 rules, same evidence | 10% | 25% | 13% |
| **Of the causes it names, wrong or unjustified** | 1 of 22 | **13 of 24** | 0 of 34 |
| Cost (running everything: 26-27) | 16.2 | 16.0 | 14.3 |

- **Supported:** v1 makes fewer false claims than v0.2, and on generated data very few. It comes
  close to running every experiment at about 60% of the cost.
- **Not supported: reliable diagnosis on real data.** On Adult the goal of at most 10% false claims
  was missed by a factor of two. When it named a cause there, it was more often wrong than right.
- **Not supported: better accuracy than a simple alternative.** A random forest on the same copies
  that may decline does about as well or better. It runs every experiment.
- **Not supported: that diagnosis leads to better repairs** than trying all of them.
- **Does not work:** recognising a cause that is not on the list (0 of 13).

Treat a named cause as a lead to check, not a finding, until this has been shown on more real data.
Full tables: [independent](../benchmarks/results/independent.md), [adult](../benchmarks/results/adult.md),
[synthetic](../benchmarks/results/synthetic.md), [few labels](../benchmarks/results/few_labels.md).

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

**Choosing.** Run the affordable experiment with the most mutual information between cause and
outcome, then update and repeat. v0.2 searched over sets of experiments. That was not better, so the
simpler rule is now the default.

**Stopping.** Name a cause only if all of these hold:

1. its posterior is at least 0.90;
2. experiments alone, without passive evidence, favour it at least 10:1 over every rival;
3. *decisive-test rule (new):* no untried experiment separates it from a rival by 3 standard
   deviations or more. If that experiment is unavailable, the case is unresolved;
4. *fit check (new):* its predictions are not contradicted by the outcomes (posterior predictive
   F-test, level 0.05). Otherwise the result is "no listed cause fits".

If no single cause fits, plausible pairs of causes are simulated and the investigation goes on with
the remaining budget. If nothing qualifies, let *J* be the information in the joint outcome of all
experiments still available, ignoring budget.

> **Proposition.** Under the outcome model, no adaptive plan over the remaining experiments can
> gain more than *J* bits in expectation.
>
> *Proof.* A plan's transcript is a function of the joint outcome vector and randomness independent
> of the mechanism. The data-processing inequality gives the result. ∎

So *J* < 0.10 justifies "not identifiable with these experiments", and a larger *J* with nothing
affordable means "budget exhausted". The bound is standard information theory; *J* is a Monte Carlo
estimate; and everything is conditional on the twins.

**Measurements by people** pause the investigation. It is a deterministic function of data,
settings and answers, so it resumes from a checkpoint and repeats exactly.

**Repairs.** Seven repairs are ranked by cross-fitted estimates on data already used. One is then
verified on untouched rows: the slice must improve and no audited group may plausibly be more than 3
points worse. The *k*-th verification on the same rows is tested at level 0.05/(*k*(*k*+1)), so all
of them together stay within 0.05. The calibration part of the check compares two estimates
without allowing for sampling noise, and can reject a good repair by chance when data is short.

**Cost.** About 100 s on one core per case here, growing with data size and the number of causes.

## 3. Assumptions and how each fails

| Assumption | If violated |
|---|---|
| The investigated slice is the faulty region | Investigates something else. Overlap above one half: 100% synthetic, 75% independent, **22% Adult** |
| Twins resemble reality | Overconfidence. Residual SD, ideally 1: 0.80 synthetic, 1.34 independent, **1.51 Adult** |
| The true cause is on the list | Should be flagged; in practice it never was |
| One or two causes per slice | One component is named, or the engine declines |
| Deployment labels are correct | Blind spot: usually read as a changed relationship |
| Annotators and re-measurement are about 97% right | Both costly tests lose their force |

## 4. Evaluation

Settings, seeds, questions and expectations were committed before any test case was generated.
Deviations are listed in the protocol; one was a code change, which did not touch diagnosis. Policies
are replayed on identical evidence. An unidentifiable case counts as correct only if the engine
declines *and* keeps the truth among its possible causes. Intervals resample seeds. With 2 to 6
seeds per track they are rough.

The *independent* track was written by a separate agent that knew what each fault means but not how
the engine simulates or tests it. That is separation of roles, not an outside team. All baselines
are ours; no third-party tool was run.

## 5. Answers to the questions fixed in advance

**1. Are false claims at most 10%, and fewer than with the v0.2 rules?** On the independent track,
yes: 1% against 10%. On Adult, **no**: 20%, against 25%, with overlapping intervals.

Where the false claims on Adult come from (analysed afterwards, `scripts/overlap_analysis.py`): all
13 arose in slices that overlapped the faulty region by half or less. In the 7 cases with better
overlap, 3 causes were named and none was false. In census data some groups are simply harder to
predict, and the search finds those first. Naming "hard to predict" there may be true of the slice
examined and is still graded as wrong, because the planted fault was missed. This suggests that
finding the right slice is the main obstacle on real data. Seven cases cannot establish it.

**2. How often is an identifiable cause named?** 40%, 28% and 75%. As expected, less than on the data
used for development. Counting only faults that raise error by at least 5 points, Adult gives 36%.
Never confirmed on independent data: a changed relationship, a model that is too simple, and truly
hard cases.

**3. Does it beat a forest that may decline?** No. On the independent track the forest reaches 53%
at 4% false claims, or 40% at 3%, against 40% at 1%. On Adult, 22% at 14% against 28% at 20%. The
engine's advantage is that it runs about 60% of the experiments, measured in cost.

**4. Does planning help?** Running everything named 37%, 28% and 85% against 40%, 28% and 75%, at
26-27 units against 14-16. Greedy information, information per cost and set planning did not differ
measurably. Random order was clearly worse.

**5. Does diagnosis lead to better repairs?** No evidence. Mean fall in error on the faulty slice,
sealed data, after verification:

| Repair chosen by | Independent | Synthetic | Adult | Few labels |
|---|---|---|---|---|
| Diagnosis, then estimate | 13.2 | 9.5 | 0 | 0 |
| Estimate over all repairs | 14.1 | 8.8 | 0 | 0 |
| Always refit on deployment rows | 13.7 | 10.3 | 0 | 1.4 |
| Best on verification data, corrected for nothing | 14.7 | 10.1 | 0 | 0 |

The verifier prevents most harm: refitting blindly harmed 15 of 55 independent and 16 of 56
synthetic cases, and none after verification. Its price is caution. On Adult, where repairs gained 2
to 3 points at best, and with 625 verification rows, it accepted almost nothing.

**6. Unlisted and double causes?** As expected, weak. An unlisted cause was never flagged as such in
13 cases; it was declined in 10 and given a false name in 3. Of 16 double causes one was fully
named, 7 had one part named, and 8 were declined.

**Few deployment labels** (a quarter of the usual, 2 seeds, 27 cases): 44% named, no false claims.
In 7 cases no slice could be confirmed. This is too small for conclusions beyond "it did not break".

**Ablations.** Only the decisive-test rule clearly earns its place: without it, false claims rise
from 1% to 5%, 20% to 25% and 0% to 9%. The fit check and the compound stage changed no headline number.
Treating experiments as independent identified more on the independent track (56% against 40%) and
less on synthetic data (65% against 75%), so the joint model is not established as better.

**Calibration error** is 0.06 on synthetic data, 0.22 independent and **0.44 on Adult**. Stated
probabilities on real data must not be taken at face value.

**Finding slices** (120 synthetic cases): the search recovers the region in 96% of cases, with
alarms on 3% of uniform data. A SliceLine-style score recovers 100% but, without a significance test,
always reports something. The search is not better than existing methods. It adds error control.

## 6. Is the benchmark sound?

- With every experiment available, a classifier trained on benchmark truth recovers the cause in 98%
  of synthetic cases, so the identifiable cases are identifiable.
- Without the decisive measurement it separates the paired faults 58% and 48% of the time, where
  chance is 50%. A larger check in v0.2 (400 cases) found 62.5% and 52.5%: one pair is only *nearly*
  indistinguishable.
- Faults planted in real rows are still planted. **No naturally occurring failure with a known cause
  has been tested.**

## 7. What the contribution is

Not new: choosing tests by information, simulation-based model comparison, matching simulations to
data, and the stopping bound. See [RELATED_WORK](RELATED_WORK.md).

The contribution is their combination for diagnosing trained-model failures: identical experiment
code on the real data and on copies that must reproduce the failure and pass a but-for test, a
benchmark that rewards declining to answer, and a platform in which people supply the measurements.
The evidence supports *cautious and economical on generated data*. It does not support
*trustworthy on real data*.

## 8. Next questions

1. Find slices that differ from how hard the same group was in training data, rather than slices
   with high error. The Adult result makes this the first priority.
2. Widen beliefs when the twins visibly misfit the user's data.
3. Make "none of these" win when it should.
4. Test on natural failures with a documented cause.
