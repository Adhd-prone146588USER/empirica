# Research proposal: baseline-conditioned failure slices

**Status:** Estimators A, B and C implemented and compared in a bounded development study. All three failed the preliminary recovery gate; the existing EMPIRICA discovery engine remains the default. No confirmatory or production claim is made.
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

Three separate alternatives have now been implemented in
`src/empirica/reference_estimators.py` and `src/empirica/excess_discovery.py`:

- **A. Matched reference rate:** fit a logistic reference-versus-deployment domain classifier to
  X only, convert its probabilities to density-ratio weights, and compare weighted historical
  error with deployment error inside candidate slices. Weights are clipped and an effective
  reference sample-size gate is applied. Historical error labels are split into independent
  selection and confirmation halves.
- **B. Conditional reference-risk model:** fit a histogram gradient-boosting model to one
  historical reference partition, then use an independent historical residual-validation
  partition as the confirmation baseline. Search uses deployment-search residuals; confirmation
  compares deployment and historical residuals in the same candidate slice. Holm-adjusted
  p-values and a Bonferroni simultaneous lower bound are used.
- **C. Coarsened subgroup baseline:** create quantile bins from reference features only and
  enumerate one- and two-feature cells. Candidate selection uses one historical error-label half;
  confirmation uses the independent second half. Low-count or out-of-range cells abstain.

The estimators are alternatives, not an ensemble. Their design details and limitations are
recorded in `benchmarks/DISCOVERY_PROTOCOL.md`. None is currently suitable to replace EMPIRICA
v0.2 based on the observed development results.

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

## 8. Implementation status and remaining research

**Completed in this branch:**

1. Implemented A (X-only density-ratio weighting), B (conditional reference-risk model with
   independent historical residual validation), and C (reference-defined coarsened cells) as
   separate methods. The original `discover()` code and default behavior remain unchanged.
2. Added tests for historical-hard subgroups, positive excess in supported regions, uniform
   deployment worsening, label/schema validation, density-ratio weights, unsupported-cell
   abstention, frozen-predictor scoring and search-only candidate selection with independent
   confirmation.
3. Reworked the benchmark to score a disjoint historical reference cohort and deployment cohorts
   using the same frozen predictor; split deployment into search and confirmation; and keep final
   truth sealed.
4. Added A/B/C to the same-case benchmark and 60-run homogeneous null diagnostic. Per-case rows,
   method summaries, protocol name and source-code hash are saved in the artifact.
5. Added CI execution and artifact retention on the fresh development seed range 1300–1302.
6. Documented the full negative result and scenario-level failure patterns. No alternative has
   been promoted to a default.

**Remaining before any confirmatory or real-world claim:**

7. Propagate uncertainty from fitting the domain classifier and B's risk model (for example with
   carefully designed nested/bootstrap procedures); strengthen formal support/overlap diagnostics;
   and evaluate sensitivity to C's binning choices.
8. Use new development seeds to improve or reject methods. Do not tune against seeds 1300–1302 and
   later present them as confirmatory.
9. Freeze a separate analysis plan and run a larger, independently authored confirmatory benchmark
   plus real failure cases with independently verified labels. Obtain independent scientific review.
10. Publish all positive and negative results. Keep v0.2 as the production/default discovery method
    unless a preregistered confirmatory evaluation demonstrates that a replacement clears the gates.

## 9. Interpretation boundary

Even a successful slice-recovery result would establish only improved localization of an injected
excess-error region under the tested data-generating conditions. It would not establish reliable
mechanism diagnosis, causal identification, natural-failure performance, or production readiness.
Those require separate evidence and independently documented real failures.


## 10. Implementation, CI and full development comparison (2026-12-26)

The prototype now includes all three estimators in `src/empirica/reference_estimators.py` and
`src/empirica/excess_discovery.py`. The main EMPIRICA discovery engine is unchanged.

- **A — matched reference:** X-only logistic domain classifier, density-ratio weighting, clipped
  weights, effective-sample-size gate, independent historical error-label halves, and held-out
  deployment confirmation.
- **B — conditional reference risk:** fit the historical error-risk model on one reference split;
  reserve another independent reference split for residual validation; confirm deployment excess
  against those held-out historical residuals rather than against zero.
- **C — coarsened reference:** reference-defined quantile cells over one or two features; independent
  historical selection/confirmation label halves; minimum cell-count and reference-range abstention.
- All methods select candidates only on deployment-search rows and confirm on disjoint deployment
  confirmation rows. The final evaluator cohort is untouched until overlap metrics are computed.
- v0.1, error-tree and SliceLine-style baselines are repository reimplementations, not exact
  reproductions of the original external systems.

**Full A/B/C development result:** CI run
[51945574524](https://github.com/Adhd-prone146588USER/empirica/actions/runs/51945574524), commit
`1fc62d741dac7c0fe0617c01f531e6d3d6fbd811`, code version
`9b087abcce0623cb010c3eb61042f3229ab2bf58f01686423d47c132b58738ff`. The run covered 12 generated
fault scenarios × 3 seeds (36 cases per method) and 60 homogeneous-error null datasets.

| Method | Confirmed finding | IoU > 0.5 | Mean IoU (misses = 0) | Null alarms |
|---|---:|---:|---:|---:|
| v0.2 split search | 36/36 (100.0%) | 30/36 (83.3%) | 0.7888 | 2/60 (3.3%) |
| A — matched reference | 13/36 (36.1%) | 1/36 (2.8%) | 0.0872 | 1/60 (1.7%) |
| B — conditional reference risk | 13/36 (36.1%) | 10/36 (27.8%) | 0.2453 | 3/60 (5.0%) |
| C — coarsened reference | 10/36 (27.8%) | 1/36 (2.8%) | 0.0363 | 3/60 (5.0%) |
| v0.1 scanner | 36/36 (100.0%) | 33/36 (91.7%) | 0.8391 | 0/60 (0.0%) |
| Error tree | 36/36 (100.0%) | 35/36 (97.2%) | 0.8922 | 2/60 (3.3%) |
| SliceLine score | 36/36 (100.0%) | 35/36 (97.2%) | 0.8074 | 1/60 (1.7%) |

A, B and C all fail the preliminary recovery gate. A and C each recovered one region above 0.5 IoU;
B recovered ten. v0.2 recovered thirty, and the tree/SliceLine-style baselines recovered 33–35.
The null alarm fractions for A/B/C were 1/60, 3/60 and 3/60 respectively, but this diagnostic is
coarse and cannot certify precise 5% family-wise error control. The lower null counts do not
compensate for poor localization.

Scenario-level recovery was sparse. B recovered in 3/3 shortcut cases, 2/3 concept-reversal cases,
2/3 systematic-label cases, and 1/3 each for concept decoupling, missingness and
label-random-plus-shortcut. A and C each only had a single above-half recovery, in the shortcut
scenario. No reference-conditioned estimator recovered above-half IoU in intrinsic, covariate,
covariate-plus-missing, label-random, train-feature-corruption or underfit conditions. With only
three seeds per scenario these are descriptive outcomes, not stable subgroup estimates.

An earlier B-only pilot (CI run 51941817750, seeds 1200–1202) used an older confirmation procedure
that tested residuals against zero and had an elevated 18.3% null alarm estimate. It is retained in
`benchmarks/DISCOVERY_PROTOCOL.md` for development chronology only; do not pool it with or treat it
as a replication of the current B estimator, which uses an independent historical
residual-validation partition.

**CI on the full A/B/C implementation** passed all five jobs:
- Python 3.11 and 3.13: 257 tests per version; Ruff and mypy passed.
- PostgreSQL platform tests: 62 passed on each Python version.
- OpenAPI contract checks on both Python versions.
- Web lint, typecheck, tests, build and generated API types.
- Python and npm security audits.
- Docker Compose startup, Playwright end-to-end tests and backup.
- The A/B/C development benchmark and artifact upload.

The artifact `discovery-study-abc-development-seeds-1300-1302` has SHA-256 digest
`85b9cf4d75220559721117eef6749ea5c0b7bb0ad665a85dbf663f29734e4f44`; it expires 2027-01-25.
Its per-case rows, aggregate results and source code hash are attached to CI run 51945574524.

**Conclusion:** the implementation and bounded comparison are complete, but the research hypothesis
has not been supported. A, B and C should remain experimental and must not replace EMPIRICA v0.2.
Independent confirmatory research, stronger uncertainty propagation and real-world validation remain
necessary. No causal, production-readiness or natural-failure reliability claim is made.
