# EMPIRICA Research Charter

## Thesis

Machine-learning evaluation often reports *where* a model performs poorly without establishing *why*. EMPIRICA will investigate whether systematic failure causes can be identified through a disciplined loop of discovery, hypothesis formation, controlled intervention, and independent verification.

## First falsifiable claim

On a benchmark with hidden, known injected failure mechanisms, EMPIRICA's discovery stage can rank the affected population slice substantially above unrelated slices, while maintaining a controlled false-discovery rate. Its investigation stage must then distinguish the injected mechanism from plausible alternatives using interventions.

## Benchmark contract

Every generated benchmark instance must record, separately from the investigator-visible data:

- Random seed and generator version.
- The exact mechanism(s) injected.
- The affected population definition.
- Expected direction of the effect.
- Which interventions should and should not reverse the failure.
- Train, validation, investigation, and final test partitions.

The investigator must never receive hidden mechanism metadata. Ground truth is used only by the evaluator.

## Initial failure mechanisms

1. **Conditional label corruption:** labels are flipped within a feature-defined subgroup.
2. **Covariate shift:** a subgroup's feature distribution changes between training and evaluation.
3. **Missingness shift:** a feature becomes selectively unavailable in a subgroup.
4. **Shortcut dependence:** a spurious feature is predictive in training but not evaluation.

The first implementation focuses on conditional label corruption. Additional mechanisms are added only with tests proving that the benchmark can distinguish them.

## Evaluation

- Slice discovery: precision@k, recall of affected population, effect-size ranking, and false-discovery rate.
- Hypothesis testing: top-1 cause accuracy, calibration of confidence, and intervention efficiency.
- Repair: change in overall and subgroup metrics, worst-group performance, calibration, and regression rate.
- Reproducibility: identical seed/configuration produces identical artifacts and metrics.

## Scientific safeguards

- Discovery data, repair-selection data, and final test data remain separate.
- Every experiment records its hypothesis, intervention, controls, seed, code/config hash, and outcome.
- Correlation is not labelled causation.
- A repair is rejected if it improves the target slice by causing unacceptable regressions elsewhere.
- Failed experiments are retained; they are not silently discarded.

## First milestone exit criteria

- Deterministic benchmark generator with hidden ground truth.
- Baseline model and transparent slice scanner.
- Tests proving the injected subgroup is discoverable without exposing its definition.
- A machine-readable run report with complete configuration and metrics.
