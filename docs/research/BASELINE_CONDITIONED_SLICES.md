# Research proposal: baseline-conditioned failure slices

**Status:** proposal only; no implementation or result is claimed.
**Baseline:** EMPIRICA 1.0.0-rc.2, immutable.
**Branch:** `research/baseline-conditioned-slices`

## 1. Motivation

The Adult semi-synthetic evaluation reports that the discovered slice overlaps the planted faulty
region by more than one half in only 22% of faulty cases. Its post-hoc overlap analysis reports
that all 13 false named causes occurred where overlap was at most one half. The current discovery
target is deployment error in a region relative to the rest of deployment data. That target
confounds a newly developed failure with a subgroup that was already difficult before deployment.

This proposal tests a different estimand: **excess deployment error relative to the historical
error expected for comparable observations**. It is not assumed to solve the problem. It can fail
under covariate shift, sparse support, changing labels, or a poorly calibrated baseline.

## 2. Estimand

For a candidate region S, estimate:

    excess(S) = P(error=1 | X in S, deployment)
                - P(error=1 | X in S, reference)

The reference error must be estimated out-of-fold on historical/reference rows, using predictions
from models that did not train on the row being scored. Deployment error uses the frozen model
whose failures are being investigated. A candidate is not interesting merely because its absolute
deployment error is high; it must have credible positive excess over its own reference.

This is an observational contrast, not a causal effect. Report it as excess risk, never as proof
that deployment caused the failure.

## 3. Data protocol and leakage controls

1. Freeze the predictor and the reference cohort before examining deployment outcomes.
2. Generate out-of-fold reference predictions with grouped or stratified folds appropriate to the
   dataset. Persist fold assignments, model/config hashes and row identifiers.
3. Split deployment rows into discovery-search and independent confirmation partitions before
   searching any slice.
4. Fit any reference-risk calibration or matching model using reference data only. Do not tune it
   against confirmation outcomes.
5. Search candidate regions on the search partition only. Confirm the finite candidate family on
   untouched deployment rows; adjust the full tested family for multiplicity.
6. Keep final benchmark truth and final test rows sealed. Do not use planted-region masks to tune
   features, thresholds, calibration, candidate count or stopping rules.
7. Log support, effective sample size, covariate overlap, missingness, confidence intervals and
   abstention reasons for every candidate.
8. If reference support is inadequate, reference risk is unstable, or calibration fails, return
   `insufficient_reference_support`; do not extrapolate a diagnosis.

## 4. Candidate estimators to compare

Implement these as separate, named baselines before selecting a default:

- **A. Matched reference rate:** match each deployment row to reference rows using propensity/
  density-ratio weights estimated from X only; compare weighted reference errors with deployment
  errors. Clip weights only under a preregistered rule and report effective sample size.
- **B. Conditional reference-risk model:** estimate E[error | X] from out-of-fold reference
  residuals, then aggregate deployment residuals (observed error minus expected reference error)
  within each candidate slice. Use cross-fitting and calibration diagnostics.
- **C. Coarsened subgroup baseline:** predefine interpretable bins or cohorts on X; compare
  deployment and reference error within supported cells. This is a lower-complexity robustness
  baseline, not a substitute for A/B.

Do not choose whichever method looks best on Adult test seeds. Select on development populations
and lock the estimator and thresholds before collecting new test seeds.

## 5. Primary hypotheses and metrics

Primary hypothesis: baseline-conditioned discovery improves recovery of planted faulty regions
without increasing false alarms on no-fault controls.

Report, per track and pooled only where justified:

- candidate detection rate and false alarm rate on no-fault controls;
- IoU, precision and recall against sealed planted regions;
- excess-risk estimate, interval coverage and calibration;
- reference-support failure / abstention rate;
- sensitivity to covariate shift, sample size, subgroup prevalence and label noise;
- results by fault family, not only aggregate averages.

The primary comparison is the current v1 discovery method versus A, B and C on identical cases,
seeds, candidate budgets and search/confirmation splits. Also compare against the existing tree,
v0.1 scanner and SliceLine-style score where computationally feasible.

## 6. Required stress tests

- No fault, but a subgroup has intrinsically high error in both reference and deployment.
- Fault injected into a historically easy subgroup.
- Fault injected into a historically difficult subgroup.
- Covariate shift with unchanged conditional labels.
- Concept change affecting a subgroup.
- Label noise in reference only and deployment only.
- Sparse or absent reference support for the deployment subgroup.
- Subgroup definition changes across time.
- A high-dimensional proxy feature that predicts subgroup membership but is unstable.
- Negative-control outcomes and random subgroup assignments.

The no-fault/hard-subgroup control is decisive: a method that rediscovers historically difficult groups
as new failures has not addressed the known problem.

## 7. Decision gates (preliminary; freeze on development data)

No new method replaces the existing default unless all are met on a newly preregistered test set:

1. Family-wise false alarm rate on no-fault controls is at most 5%, with uncertainty reported.
2. Fault-region recovery improves materially over v1 (target: at least +20 percentage points in
   mean IoU-over-0.5 recovery), without trading this for higher false alarms.
3. Nominal 95% intervals have empirically defensible coverage on the stress-test suite.
4. Insufficient support produces abstention rather than confident extrapolation.
5. Performance is not driven by one fault family, one seed, or one dataset.
6. All comparisons, exclusions and deviations are published, including negative results.

These are research gates, not established properties. They must be finalized before new test data
is generated, not adjusted after seeing outcomes.

## 8. Implementation sequence

1. Add a separate module and data structure for reference-conditioned discovery; do not change
   `discover()` or current benchmark defaults.
2. Add unit tests for leakage, fold isolation, weighting, effective sample size, support checks,
   interval behavior and deterministic seeds.
3. Add synthetic tests where absolute error is high but excess error is zero, and vice versa.
4. Add a benchmark track using existing development populations only.
5. Compare A/B/C and select (or reject) a method on development data.
6. Freeze a new protocol, code hash, seeds and analysis plan.
7. Collect new Adult and independently authored test cases. Do not reuse the existing Adult test
   results as confirmatory evidence.
8. Update the technical report with the complete comparison, including failure analysis.

## 9. Interpretation boundary

Even a successful slice-recovery result would establish only improved localization of an injected
excess-error region under the tested data-generating conditions. It would not establish reliable
mechanism diagnosis, causal identification, natural-failure performance, or production readiness.
Those require separate evidence and independently documented real failures.


## 10. Prototype implementation status (2026-12-26)

A first isolated prototype now exists in `src/empirica/excess_discovery.py`. It:

- accepts out-of-fold reference errors (or errors from a genuinely held-out historical cohort);
- fits the reference-risk regressor on reference rows only;
- searches one- and two-condition regions on a deployment search split;
- confirms selected candidates on a disjoint deployment confirmation split;
- applies Holm adjustment to the confirmation family; and
- abstains when the candidate lacks nearest-neighbour support in the reference cohort.

A helper produces deterministic stratified out-of-fold errors for the same learner recipe. This estimates the training procedure's reference risk, not the in-sample error of the final fitted model. The benchmark comparison in `src/empirica/benchmark/discovery_study.py` includes the prototype as a separate method, with a no-fault alarm calculation.

**This is an implementation milestone, not a validated result.** The unit tests and CI must pass, then the discovery study must be run on development seeds. No test-set claim is made here. The exact frozen-model estimand is preferable when a genuinely held-out historical cohort is available.
