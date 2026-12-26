# Independent code-and-design audit: reference-conditioned estimators

**Review date:** 2026-12-26  
**Reviewed branch:** `research/baseline-conditioned-slices`  
**Scope:** source-level review of Estimators A, B and C, the development protocol, and the reported A/B/C benchmark. This is an additional technical review, not an external peer review, independent replication, or statistical certification.

## Decision

- Keep EMPIRICA v0.2 as the default discovery engine.
- Keep A/B/C experimental and do not merge them into production defaults.
- Do not describe the 1300–1302 study as confirmatory or its null alarm fractions as calibrated type-I error.
- The proposed 1400–1404 / 1500–1519 run is useful as a fresh-seed development stress test, but it is not an independent confirmatory study: the methods, benchmark, and analysis have already been inspected during development.

## What is sound in the current design

1. The benchmark fits one predictor on a training partition, freezes it, and scores historical reference, deployment, and final evaluation cohorts with that same predictor.
2. Candidate selection uses deployment-search rows; confirmation uses disjoint deployment-confirmation rows.
3. A and C split historical error labels between selection and confirmation. B fits its historical risk model on one reference partition and reserves another for residual validation.
4. The protocol correctly labels the target as observational excess error / association, not a causal effect.
5. The reported negative result is not hidden: A/B/C are compared against v0.2 and heuristic baselines, with misses counted as zero in the unconditional IoU metrics.
6. The protocol explicitly warns that 60 null datasets are a coarse smoke test and that the heuristic baselines estimate a different quantity (slice-versus-complement lift) from reference-conditioned excess.

## Findings and required follow-up

### F1 — No confirmatory error-rate evidence yet (blocking for scientific claims)

The reported study has 36 generated fault cases per method and 60 homogeneous-error null datasets, with only three seeds per eligible scenario. This is enough to reject the proposed estimators as current replacements on this development benchmark; it is not enough to establish stable scenario-specific recovery or calibrated family-wise false-positive control.

**Required:** retain per-case outputs; report binomial uncertainty for each alarm rate; add substantially more independent null populations and seeds; keep homogeneous, historically-hard, and covariate-shift controls separate. Do not tune thresholds against the fresh-seed results and then call the same run confirmatory.

### F2 — Estimator A omits domain-model uncertainty (blocking for inferential claims)

The density-ratio weights come from a fitted logistic domain classifier, are clipped, and are then treated as fixed in the weighted reference-rate variance calculation. The current Welch-style uncertainty therefore does not propagate uncertainty from fitting the domain classifier or from clipping / model misspecification. The logistic model can also miss nonlinear support differences.

**Required:** evaluate calibration and overlap of the domain classifier; report weight distributions, maximum weight, effective sample size, and sensitivity to clipping; compare against flexible domain models only in a development phase; for inference, use a defensible procedure that propagates nuisance-model uncertainty (for example, a prespecified cross-fitting / bootstrap design that refits the domain model).

### F3 — Estimator B omits historical-risk-model fitting uncertainty (blocking for inferential claims)

B compares deployment residuals with residuals in a held-out historical validation partition, which avoids reusing the same historical labels for fitting and confirmation. However, both residual sets depend on a risk model fitted to the historical fit partition. The reported Welch calculation conditions on that fitted model and does not propagate its estimation uncertainty.

**Required:** test calibration under repeated historical sampling and refitting; evaluate a prespecified cross-fitting or nested bootstrap approach; retain the current limitation in all reports until addressed.

### F4 — Estimator C's cell estimates are sparse and discretization-sensitive

C uses reference-defined one- and two-feature quantile cells and minimum-count gates. This is interpretable, but results depend on bin count, tied quantiles, support thresholds, and cell counts. The three-seed benchmark already shows very weak localization.

**Required:** report cell counts and bin-edge stability; predeclare sensitivity analyses for bin count and minimum support; do not select the best configuration on the same evaluation seeds.

### F5 — The compared methods do not share one estimand

A/B/C target excess risk relative to a historical reference. The v0.1 scanner, error tree, and SliceLine-style baselines target slice-versus-complement lift. Their localization metrics can be compared on planted regions, but their statistical detection quantities and null behavior should not be described as direct like-for-like inferential comparisons.

**Required:** keep the estimand distinction adjacent to every comparison table; add a matched-estimand comparator if making claims about statistical superiority.

### F6 — Data-generating benchmark limitations

The current benchmark uses generated fault scenarios and reimplementations of external heuristic methods, not exact reproductions. Three seeds per scenario cannot establish robustness to realistic deployment processes.

**Required:** add blinded, independently authored scenarios and real operational failure cases with suitable governance; document which baselines are reimplementations; seek external review before making general claims.

## Fresh-seed development run: execution contract

Run exactly the protocol's stated command on the reviewed research branch:

```bash
empirica discovery --seeds 1400-1404 --no-fault-seeds 1500-1519 --output artifacts/discovery-study.json --workers 2
```

Before execution:
- record the full commit SHA and package-source `code_version`;
- verify the command and protocol match the committed branch;
- ensure seeds 1400–1404 and 1500–1519 have not been used in any prior run;
- do not alter estimators, thresholds, benchmark scenario definitions, or analysis after inspecting outcomes.

After execution:
- preserve the exact JSON artifact and SHA-256 alongside the workflow run;
- report each fault scenario separately, with unconditional recovery (misses = 0), precision/recall conditional on a finding, and uncertainty intervals;
- report all three negative controls separately, with denominators and intervals;
- compare with the historical development study descriptively only;
- treat any method/configuration changes prompted by results as a new development cycle requiring another untouched seed set.

## Release gate

A/B/C remain research-only until a separate confirmatory protocol is frozen, adequately powered independent evaluation is completed, nuisance-model uncertainty and multiplicity are handled defensibly, and external reviewers have examined the estimand, data splits, code, and artifacts. No new benchmark result alone authorizes a production switch.
