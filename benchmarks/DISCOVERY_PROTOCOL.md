# Discovery-study protocol v1

## Status and interpretation

This is an **exploratory development study**, not a confirmatory evaluation and not an independent replication. The seed range below is reserved for the bounded CI run, but the method and benchmark implementation have already been inspected and modified during development. Results must not be used to claim superiority, deployment readiness, or a controlled false-positive rate.

The study compares one reference-conditioned estimator (Estimator B) with four benchmark baselines. Estimators A and C from the proposal are not implemented and are not part of this comparison.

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
- **reference-conditioned:** Estimator B, with search/confirmation separation, a one-sided test of positive within-slice excess residual, Holm-adjusted p-values and a Bonferroni simultaneous lower bound. Reference support is gated by a nearest-neighbour coverage heuristic.
- **v0.1 scanner:** benchmark reimplementation using the legacy scanner and its BH-adjusted search ranking; the top selected candidate is independently confirmed.
- **error tree:** depth-2 decision-tree candidate selection on search rows; the selected candidate is independently confirmed.
- **SliceLine score:** candidate-grid scoring on search rows; the selected candidate is independently confirmed.

The three heuristic baselines are reimplementations in this repository, not exact reproductions of the original external systems. Their confirmation tests are a common one-candidate Fisher exact test against the confirmation-set complement. Estimator B tests a different estimand (excess over estimated historical risk); its lift is therefore not subtracted from a final slice-vs-complement lift.

## Metrics

- `found`: share of all cases with a confirmed candidate.
- `recovered_iou_over_half`: share of all cases where a confirmed candidate has IoU > 0.5 against the planted region. Misses count as zero.
- `mean_iou`: mean IoU over all cases, with misses counted as zero.
- `precision_when_found` and `recall_when_found`: conditional means among cases with a confirmed candidate; they are not unconditional metrics.
- `confirm_lift_gap_when_comparable`: confirmation lift minus final-test slice-vs-complement lift for methods with that same estimand. It is intentionally null for reference-conditioned excess.

The null diagnostic runs 60 independent homogeneous-error datasets, each with separate reference, search and confirmation partitions. Its estimate is coarse (one run is 1/60, about 1.7 percentage points); it is a smoke test, not evidence that a nominal error rate is controlled at 5%.

## Bounded development run

The CI run uses seeds **1200–1202** across all eligible generated fault scenarios, with two workers, plus the fixed 60-run homogeneous null diagnostic:

```bash
empirica discovery --seeds 1200-1202 --output artifacts/discovery-study.json --workers 2
```

Scenarios marked as withheld, `none`, and `deploy_label_error` are excluded from the recovery average. `deploy_label_error` is excluded because the final evaluator labels are clean, making the method's observed deployment label errors incomparable to final-test error.

The JSON artifact records the package-source `code_version`, protocol path, aggregate summaries, null-diagnostic rates and per-case records. Preserve the artifact with the exact workflow run when reporting or comparing results.

## What this protocol cannot establish

- Three seeds are far too few for stable scenario-level estimates or tight uncertainty intervals.
- These are generated benchmark populations, not independent real-world replications.
- The study does not compare against Estimators A or C.
- Nearest-neighbour coverage is a heuristic, not a formal support/overlap guarantee.
- The confirmation t-test conditions on the fitted historical-risk model; uncertainty from estimating that model is not propagated into the p-value or lower confidence bound. The null diagnostic is only a coarse smoke test and does not resolve this limitation.
- OOF reference errors remain available as a utility, but this study's primary path uses the held-out historical cohort scored by the frozen predictor.
- A result on these development seeds cannot be re-labelled confirmatory after the fact. A separate protocol, new seeds, and preferably an independently authored benchmark are required.

Do not promote this method to a production default or claim it outperforms existing approaches based only on this study.
