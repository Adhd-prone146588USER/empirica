# Discovery-study protocol v1

## Status and interpretation

This is an **exploratory development study**, not a confirmatory evaluation and not an independent replication. The seed range below is reserved for the bounded CI run, but the method and benchmark implementation have already been inspected and modified during development. Results must not be used to claim superiority, deployment readiness, or a controlled false-positive rate.

The study compares all three proposed reference-conditioned estimators (A, B and C) with EMPIRICA v0.2 split search and three benchmark baselines. The A/B/C methods are alternatives, not components of one ensemble.

## Frozen evaluation partitions

For each generated case:

1. Split the labelled historical training cohort once, stratified by class: 75% predictor-fit cohort and 25% historical reference cohort.
2. Fit one predictor on the 75% fit cohort. Freeze it.
3. Score the held-out historical reference cohort, deployment search cohort, deployment confirmation cohort, and final evaluator cohort with that same frozen predictor.
4. Select candidate slices using the deployment search cohort only.
5. Confirm candidates on the disjoint deployment confirmation cohort only.
6. Evaluate overlap and predictive-error metrics on the sealed final cohort only.

The 25% historical reference partition is not used to fit the predictor. The historical risk model in Estimator B is fit to that cohort's errors from the frozen predictor. This gives the reference-risk model an honestly held-out historical target while keeping predictor identity fixed across historical and deployment scoring.

## Compared methods

- **v0.2 split search:** native split-search method, with independent confirmation and Holm-adjusted Fisher exact tests.
- **A — matched reference:** fit a logistic domain classifier to reference-versus-deployment features only, convert its probabilities to density-ratio weights, and compare search/confirmation error rates against weighted historical rates within each candidate slice. The weight cap and minimum effective reference sample size are fixed in the configuration. Reference error labels are split into independent candidate-selection and confirmation halves.
- **B — conditional reference risk:** split the historical reference cohort into a risk-model fit partition and an independent residual-validation partition. Fit histogram gradient boosting on the first, then compare candidate-slice deployment residuals with held-out historical residuals on confirmation. It uses a Welch-style test, Holm-adjusted p-values and a Bonferroni simultaneous lower bound; nearest-neighbour coverage is a heuristic. Candidates abstain unless both historical fit and validation partitions contain at least 20 rows in the slice and the deployment confirmation partition contains at least 20 rows. It accounts for held-out residual sampling variance but does not propagate risk-model fitting uncertainty.
- **C — coarsened reference:** create reference-only quantile bins and enumerate one- and two-feature cells. Candidate selection compares search errors to one historical half's cell rate; confirmation compares deployment confirmation errors with the independent second historical half. Cells below the minimum historical count or outside the observed reference feature range are rejected.
- **v0.1 scanner:** benchmark reimplementation using the legacy scanner and its BH-adjusted search ranking; the top selected candidate is independently confirmed.
- **error tree:** depth-2 decision-tree candidate selection on search rows; the selected candidate is independently confirmed.
- **SliceLine score:** candidate-grid scoring on search rows; the selected candidate is independently confirmed.

The three heuristic baselines are reimplementations in this repository, not exact reproductions of the original external systems. Their confirmation tests are a common one-candidate Fisher exact test against the confirmation-set complement. A, B and C estimate excess over a historical baseline, whereas those heuristic baselines estimate slice-versus-complement lift; these quantities are not subtracted from one another.

## Metrics

- `found`: share of all cases with a confirmed candidate.
- `recovered_iou_over_half`: share of all cases where a confirmed candidate has IoU > 0.5 against the planted region. Misses count as zero.
- `mean_iou`: mean IoU over all cases, with misses counted as zero.
- `precision_when_found` and `recall_when_found`: conditional means among cases with a confirmed candidate; they are not unconditional metrics.
- `confirm_lift_gap_when_comparable`: confirmation lift minus final-test slice-vs-complement lift for methods with that same estimand. It is intentionally null for reference-conditioned excess.

The null diagnostic runs 60 independent homogeneous-error datasets, each with separate reference, search and confirmation partitions. Its estimate is coarse (one run is 1/60, about 1.7 percentage points); it is a smoke test, not evidence that a nominal error rate is controlled at 5%.

## Bounded development run

The next bounded development run uses fresh seeds **1400–1404** across all eligible generated fault scenarios. It also runs a separate generated no-fault track on seeds **1500–1519**. The command runs 60 replicates each of three synthetic negative controls: homogeneous error, an unchanged but historically difficult subgroup, and covariate shift with an unchanged conditional error function.

```bash
empirica discovery --seeds 1400-1404 --no-fault-seeds 1500-1519 --output artifacts/discovery-study.json --workers 2
```

Scenarios marked as withheld, `none`, and `deploy_label_error` are excluded from the fault-recovery average. The `none` scenario is evaluated separately and contributes only a per-method false-alarm rate; its arbitrary generated slice is not treated as planted ground truth. `deploy_label_error` is excluded because the final evaluator labels are clean, making the method's observed deployment label errors incomparable to final-test error.

The three synthetic controls isolate different failure modes. The homogeneous control has constant error probability. The historically-hard control has elevated error above a fixed feature threshold in reference, search and confirmation cohorts without any deployment change. The covariate-shift control shifts one feature's marginal distribution between reference and deployment while keeping the conditional error function fixed. All use disjoint reference, search and confirmation rows. Each control reports its own alarm rate; none is folded into IoU recovery.

The JSON artifact records the package-source `code_version`, protocol path, aggregate summaries, generated no-fault rates, all three control alarm rates and per-case fault records. Preserve the artifact with the exact workflow run when reporting or comparing results. Previous development runs (1300–1302) remain historical and are not overwritten.


## Full A/B/C development comparison (CI run 51945574524)

The full comparison completed on commit `1fc62d741dac7c0fe0617c01f531e6d3d6fbd811`,
with package source code version
`9b087abcce0623cb010c3eb61042f3229ab2bf58f01686423d47c132b58738ff`. It evaluated 12
eligible fault scenarios × 3 seeds (36 cases per method), seven methods, and 60 homogeneous-error
null datasets. There are 252 per-method case rows in the JSON artifact.

| Method | Found | IoU > 0.5, all cases | Mean IoU, misses = 0 | Precision when found | Recall when found | Null alarms |
|---|---:|---:|---:|---:|---:|---:|
| v0.2 split search | 36/36 (100.0%) | 30/36 (83.3%) | 0.7888 | 0.8435 | 0.8542 | 2/60 (3.3%) |
| A — matched reference | 13/36 (36.1%) | 1/36 (2.8%) | 0.0872 | 0.4688 | 0.3227 | 1/60 (1.7%) |
| B — conditional reference risk | 13/36 (36.1%) | 10/36 (27.8%) | 0.2453 | 0.8153 | 0.7819 | 3/60 (5.0%) |
| C — coarsened reference | 10/36 (27.8%) | 1/36 (2.8%) | 0.0363 | 0.3380 | 0.1531 | 3/60 (5.0%) |
| v0.1 scanner | 36/36 (100.0%) | 33/36 (91.7%) | 0.8391 | 0.8916 | 0.9278 | 0/60 (0.0%) |
| Error tree | 36/36 (100.0%) | 35/36 (97.2%) | 0.8922 | 0.9580 | 0.9297 | 2/60 (3.3%) |
| SliceLine score | 36/36 (100.0%) | 35/36 (97.2%) | 0.8074 | 0.9571 | 0.8274 | 1/60 (1.7%) |

Precision and recall are conditional on a confirmed finding. Mean IoU and the IoU-over-0.5 recovery
fraction count misses as zero. The null-alarm fraction is a coarse estimate from only 60 datasets;
one alarm changes the estimate by 1.7 percentage points. It is a smoke test, not a precise estimate
of family-wise type-I error.

All three proposed reference-conditioned estimators fail the preliminary recovery gate in this
development run. A and C each recover a slice above 0.5 IoU in only 1/36 cases (2.8%); B does so in
10/36 (27.8%). The existing v0.2 method recovers in 30/36 (83.3%), and the three benchmark
heuristics recover in 33–35/36 cases (91.7–97.2%). Lower null alarm rates do not compensate for
such poor localization: A has 1/60, B and C have 3/60 each, but their detection/recovery rates are
far below the comparators. None should replace the existing discovery engine.

The scenario breakdown shows that B is the only reference-conditioned candidate with repeated
recovery in the shortcut family (3/3), concept reversal (2/3), and systematic label fault (2/3).
It also recovers 1/3 for concept decoupling, missingness, and the label-random-plus-shortcut
compound scenario. A and C each recover above 0.5 IoU only once, in the shortcut scenario (1/3).
No A/B/C estimator recovers above 0.5 IoU in the intrinsic, covariate, covariate-plus-missing,
label-random, train-feature-corruption or underfit scenarios in this three-seed run. By contrast,
v0.2 exceeds 0.5 IoU in 30/36 cases.

| Fault scenario | A: IoU > 0.5 | B: IoU > 0.5 | C: IoU > 0.5 | v0.2: IoU > 0.5 |
|---|---:|---:|---:|---:|
| concept decouple | 0/3 | 1/3 | 0/3 | 2/3 |
| concept reverse | 0/3 | 2/3 | 0/3 | 3/3 |
| covariate | 0/3 | 0/3 | 0/3 | 3/3 |
| covariate + missing | 0/3 | 0/3 | 0/3 | 3/3 |
| intrinsic | 0/3 | 0/3 | 0/3 | 3/3 |
| label random | 0/3 | 0/3 | 0/3 | 1/3 |
| label random + shortcut | 0/3 | 1/3 | 0/3 | 2/3 |
| label systematic | 0/3 | 2/3 | 0/3 | 3/3 |
| missing | 0/3 | 1/3 | 0/3 | 2/3 |
| shortcut | 1/3 | 3/3 | 1/3 | 3/3 |
| train feature corruption | 0/3 | 0/3 | 0/3 | 2/3 |
| underfit | 0/3 | 0/3 | 0/3 | 3/3 |

These are descriptive counts with only three seeds per scenario, not stable subgroup estimates.
The B-only pilot below is retained solely as a historical development milestone; its earlier
confirmation design was different, so its metrics should not be pooled with or treated as a
replication of the current B estimator.

CI run [51945574524](https://github.com/Adhd-prone146588USER/empirica/actions/runs/51945574524)
passed all five jobs: Python 3.11 and 3.13 unit suites (257 passed per version), PostgreSQL tests
(62 passed per version), Ruff, mypy, OpenAPI contract checks, web lint/typecheck/tests/build/API
types, security audits, Docker Compose startup, Playwright end-to-end tests and backup. The same
run executed and uploaded the development benchmark artifact
`discovery-study-abc-development-seeds-1300-1302`.

Artifact SHA-256:
`85b9cf4d75220559721117eef6749ea5c0b7bb0ad665a85dbf663f29734e4f44`.
It expires 2027-01-25. The benchmark is exploratory only, not a confirmatory evaluation or
independent replication.

## Initial Estimator B-only pilot (superseded; CI run 51941817750)

The bounded run completed on commit `6a1cff5e650cf1400e44e244f7fc2666f035d03e`, with code version
`e711db00c4052ee6c02513f613321e2a683428bf813368cb88a6b07fca1e624c`. It evaluated 12 eligible
fault scenarios × 3 seeds (36 cases per method) and 60 homogeneous-error null datasets.

| Method | Found | IoU > 0.5, all cases | Mean IoU, misses = 0 | Precision when found | Recall when found | Null alarms |
|---|---:|---:|---:|---:|---:|---:|
| v0.2 split search | 36/36 (100.0%) | 36/36 (100.0%) | 0.8755 | 0.9247 | 0.9494 | 2/60 (3.3%) |
| Reference-conditioned B | 24/36 (66.7%) | 10/36 (27.8%) | 0.2958 | 0.5180 | 0.5643 | 11/60 (18.3%) |
| v0.1 scanner | 36/36 (100.0%) | 27/36 (75.0%) | 0.7249 | 0.7518 | 0.8878 | 0/60 (0.0%) |
| Error tree | 36/36 (100.0%) | 23/36 (63.9%) | 0.6638 | 0.6808 | 0.8651 | 2/60 (3.3%) |
| SliceLine score | 36/36 (100.0%) | 31/36 (86.1%) | 0.7997 | 0.8561 | 0.8538 | 1/60 (1.7%) |

Precision and recall are conditional on a confirmed finding. Mean IoU and the IoU-over-0.5 recovery
fraction count missed findings as zero. The null-alarm fraction is a coarse estimate from only 60
datasets; do not interpret these point estimates as precise calibrated family-wise error rates.

Estimator B failed both relevant preliminary gates in this development run: its IoU-over-0.5
recovery was far below v0.2, and its observed null-alarm fraction (11/60) exceeded the 5% target.
Its overall detection rate was also lower. The current implementation should **not** replace the
existing discovery method and should not be described as an improvement.

The failure was not uniform across scenarios. B recovered the planted region most consistently in
the shortcut scenario (3/3 cases with IoU > 0.5), and in 2/3 cases for concept reversal and
systematic label faults. It had no IoU > 0.5 recoveries for intrinsic, covariate, label-random,
train-feature-corruption or underfit scenarios, and found no candidate in the
label-random-plus-shortcut compound scenario (0/3). These are descriptive counts with only three
seeds per scenario, not stable subgroup estimates.

This is a negative exploratory result, not a confirmatory test. The model-fitting uncertainty in
the reference-risk regressor is not propagated into B's confirmation p-values or confidence bound;
the null smoke test is therefore especially important and currently flags a serious calibration
problem. Do not tune on these seeds and then reuse them as confirmatory evidence. Any revised
Estimator B, or any future A/C implementation, needs new development seeds, a separate locked
confirmatory protocol, stronger uncertainty treatment and independent review.

Artifact: `discovery-study-development-seeds-1200-1202`, uploaded by CI run
[51941817750](https://github.com/Adhd-prone146588USER/empirica/actions/runs/51941817750).
Its recorded SHA-256 digest is
`ec03ea082c52136f2a3d9bee7195b08e72220a0ffaac2958b1ebab72323f096e`; it expires 2027-01-25.

## What this protocol cannot establish

- Three seeds are far too few for stable scenario-level estimates or tight uncertainty intervals.
- These are generated benchmark populations, not independent real-world replications.
- A's domain-classifier weights can be misspecified under nonlinear or complex covariate shift; the cap trades variance for bias, and uncertainty in the fitted propensity model is not propagated.
- B's held-out residual-validation cohort accounts for historical residual sampling variance, but uncertainty from fitting the risk model is not propagated into the p-value or lower confidence bound.
- C is a low-complexity one-/two-feature coarsening; it can miss interactions beyond two features and depends on the chosen bin count and minimum cell support.
- The reference support checks for all three estimators are diagnostics, not formal overlap guarantees.
- OOF reference errors remain available as a utility, but the primary benchmark path uses a held-out historical cohort scored by the frozen predictor.
- The null diagnostic has only 60 runs and cannot establish a precise family-wise false-alarm rate.
- A result on these development seeds cannot be labelled confirmatory. A separate locked protocol, new seeds and preferably an independently authored benchmark are required.

Do not promote this method to a production default or claim it outperforms existing approaches based only on this study.
