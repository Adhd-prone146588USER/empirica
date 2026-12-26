# Research proposal: baseline-conditioned failure slices

**Status:** experimental Estimator B prototype implemented; the bounded development benchmark reported a negative result. No confirmatory or production claim is made.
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

The reference error may be estimated in either of two ways:

- **Held-out historical cohort (preferred for the frozen-model estimand):** fit the predictor on a
  historical fit cohort, then score a disjoint historical reference cohort and deployment rows
  with that exact same frozen predictor.
- **Out-of-fold (OOF) reference errors:** score each historical row using a model that did not train
  on it. This estimates the risk of the learner training procedure, not the in-sample error of one
  final model fitted on every historical row.

The bounded development benchmark uses the held-out-cohort design. A candidate is not interesting
merely because its absolute deployment error is high; it must have credible positive excess over
its own reference.

This is an observational contrast, not a causal effect. Report it as excess risk, never as proof
that deployment caused the failure.

## 3. Data protocol and leakage controls

1. Freeze the predictor and the reference cohort before examining deployment outcomes.
2. Prefer a disjoint historical reference cohort scored by the frozen predictor. If OOF estimates
   are used instead, record that the estimand is learner-procedure risk; persist fold assignments,
   model/config hashes and row identifiers.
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

## 8. Implementation and remaining sequence

**Completed in this prototype branch:**

1. Added an isolated Estimator B module; the existing `discover()` engine and defaults remain
   unchanged.
2. Added tests for historically hard controls, newly elevated excess error, uniform deployment
   worsening, binary-input validation, schema checks, deterministic OOF scoring, and search-only
   candidate selection with independent confirmation.
3. Added a bounded benchmark with a held-out historical cohort scored by the same frozen predictor,
   deployment search/confirmation separation, sealed final evaluation and raw per-case output.
4. Added CI execution and artifact retention for the development study.

**Still required before the proposal is complete:**

5. Implement Estimators A and C as separate, tested alternatives; neither exists in this branch.
6. Address uncertainty from fitting the reference-risk model, improve support/overlap diagnostics,
   and investigate the elevated null-alarm rate observed for Estimator B.
7. Develop and select alternatives only on new development seeds. Do not tune against the reported
   seeds and later relabel them as confirmatory.
8. Freeze a separate confirmatory protocol and collect new real-data and independently authored
   cases. An independent scientific review is still required.
9. Publish the complete A/B/C comparison and all negative results before considering a default.

## 9. Interpretation boundary

Even a successful slice-recovery result would establish only improved localization of an injected
excess-error region under the tested data-generating conditions. It would not establish reliable
mechanism diagnosis, causal identification, natural-failure performance, or production readiness.
Those require separate evidence and independently documented real failures.


## 10. Prototype implementation and exploratory result status (2026-12-26)

A first isolated implementation of **Estimator B only** exists in
`src/empirica/excess_discovery.py`. It:

- accepts binary OOF reference errors or errors from a genuinely held-out historical cohort;
- fits the reference-risk regressor on reference rows only;
- searches one- and two-condition regions on a deployment search split;
- confirms selected candidates on disjoint deployment confirmation rows;
- applies Holm adjustment to the confirmation family and uses a Bonferroni simultaneous lower
  bound; and
- abstains when a candidate fails the nearest-neighbour reference-coverage heuristic.

The nearest-neighbour coverage check is not a formal support/overlap guarantee. The confirmation
t-test conditions on the fitted reference-risk model and does not propagate uncertainty from
estimating that model. A helper still provides deterministic stratified OOF errors, but the
benchmark uses a held-out historical cohort scored by the same frozen predictor as deployment.

The discovery benchmark now compares the native v0.2 split-search method, Estimator B, and three
heuristic baselines. Candidate selection for each heuristic is restricted to the search partition;
each selected candidate is confirmed on untouched deployment rows. The heuristic baselines are
repository reimplementations, not exact reproductions of the original external systems. The
existing EMPIRICA discovery engine is not modified.

**Observed development result:** CI run
[51941817750](https://github.com/Adhd-prone146588USER/empirica/actions/runs/51941817750), commit
`6a1cff5e650cf1400e44e244f7fc2666f035d03e`, evaluated 36 generated cases across seeds 1200–1202.
Estimator B confirmed a candidate in 24/36 cases (66.7%), recovered IoU > 0.5 in 10/36 (27.8%),
and had mean IoU 0.296 with misses counted as zero. The v0.2 split-search method recovered IoU > 0.5
in 36/36 cases (100%) with mean IoU 0.875. In 60 homogeneous-error null datasets, B alarmed in
11/60 (18.3%) versus 2/60 (3.3%) for v0.2.

This is a **negative exploratory result**: the current Estimator B implementation fails the
preliminary recovery and null-alarm gates. It must not replace the existing discovery method and
must not be presented as an improvement. Full method metrics, scenario-level observations,
limitations and the artifact digest are recorded in `benchmarks/DISCOVERY_PROTOCOL.md`.

The same CI run passed Python 3.11 and 3.13 tests (250 tests per version), PostgreSQL platform tests
(62 per version), Ruff, mypy, OpenAPI contract checks, web tests/build/type checks, security audits,
Docker Compose startup, Playwright end-to-end tests and backup. The development-study artifact
`discovery-study-development-seeds-1200-1202` is attached to that workflow run.

**Remaining research scope:** Estimators A and C are not implemented; reference-model uncertainty
and formal support guarantees remain unresolved; the study uses only three development seeds and
generated populations. A separate locked confirmatory evaluation and independent review are
required. No production-readiness or real-world reliability claim is made.
