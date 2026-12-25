# Faults in real rows (UCI Adult)

Seeds 930–934; 70 graded cases; 16 twins kept of 64 per mechanism. Collected with code `0ab52ab6926e`, evaluated with `9d66adbc3cbc`.

Column guide. *Cause identified* and *wrong cause*: identifiable cases only. *Correctly declined*: cases where the needed experiment is unavailable. *False claims*: all graded cases in which a cause was asserted that is wrong or that the evidence could not justify. Lower is better for Brier, calibration error and cost. Intervals resample seeds.

## Diagnosis

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| EMPIRICA | 28% (25%–32%) | 18% | 40% | 20% | 0.91 | 0.44 | 16.0 |
| v0.2 decision rules | 25% (25%–25%) | 15% | 25% | 25% | 0.90 | 0.38 | 11.6 |
| engine, greedy per cost | 28% (25%–32%) | 18% | 35% | 20% | 0.94 | 0.44 | 15.3 |
| engine, budgeted sets | 25% (18%–32%) | 18% | 35% | 20% | 0.94 | 0.43 | 15.3 |
| engine, cheapest first | 28% (25%–32%) | 18% | 35% | 20% | 0.94 | 0.44 | 16.5 |
| engine, runs everything | 28% (20%–35%) | 18% | 35% | 20% | 0.95 | 0.46 | 26.2 |
| engine, random order (3 repeats) | 17% (12%–22%) | 9% | 28% | 14% | 0.94 | 0.48 | 18.5 |
| passive evidence only (always answers) | 28% (20%–35%) | 72% | 0% | 83% | 1.04 | 0.48 | 0.0 |
| expert checklist (runs everything) | 48% (35%–62%) | 52% | 0% | 71% | 1.18 | 0.58 | 26.2 |
| random forest on twins (runs everything) | 45% (38%–55%) | 55% | 0% | 72% | 0.77 | 0.29 | 26.2 |

## If the forest may decline

Same random forest, still running every experiment, but answering only above a probability threshold.

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| forest, answers above 0.5 | 45% (38%–55%) | 40% | 10% | 57% | 0.75 | 0.29 | 26.2 |
| forest, answers above 0.6 | 42% (32%–52%) | 35% | 25% | 45% | 0.75 | 0.29 | 26.2 |
| forest, answers above 0.7 | 35% (28%–42%) | 22% | 35% | 32% | 0.75 | 0.29 | 26.2 |
| forest, answers above 0.8 | 22% (18%–25%) | 10% | 55% | 14% | 0.75 | 0.29 | 26.2 |
| forest, answers above 0.9 | 0% (0%–0%) | 2% | 65% | 5% | 0.75 | 0.29 | 26.2 |

## Ablations

Columns as above. The adequacy check can only turn claims into abstentions.

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| full engine | 28% (25%–32%) | 18% | 40% | 20% | 0.91 | 0.44 | 16.0 |
| no decisive-test rule | 28% (25%–32%) | 18% | 40% | 25% | 0.91 | 0.44 | 15.9 |
| no adequacy check | 28% (25%–32%) | 18% | 40% | 20% | 0.91 | 0.44 | 16.0 |
| no compound stage | 28% (25%–32%) | 18% | 40% | 20% | 0.91 | 0.44 | 16.0 |
| independent likelihoods | 30% (25%–35%) | 20% | 30% | 22% | 0.94 | 0.42 | 15.2 |
| observations at full weight | 28% (25%–32%) | 18% | 20% | 20% | 1.10 | 0.56 | 16.0 |
| no intervention requirement | 32% (28%–38%) | 20% | 40% | 22% | 0.90 | 0.44 | 15.1 |

## Budget

| Budget | Cause identified | False claims | Mean cost |
|---|---|---|---|
| 8.0 | 2% | 2% | 8.0 |
| 12.0 | 5% | 6% | 11.4 |
| 16.0 | 12% | 11% | 14.0 |
| 20.0 | 28% | 20% | 16.0 |
| 24.0 | 28% | 20% | 16.4 |
| 28.0 | 28% | 20% | 16.9 |

## By scenario (EMPIRICA)

| Scenario | Family | n | Grades | Leading mechanism | Cost |
|---|---|---|---|---|---|
| none | identifiable | 5 | abstain 3, correct 2 | intrinsic_difficulty 4, concept_change 1 | 14.5 |
| intrinsic | identifiable | 5 | abstain 3, correct 2 | intrinsic_difficulty 5 | 18.7 |
| label_random | identifiable | 5 | abstain 4, wrong 1 | intrinsic_difficulty 3, concept_change 1, training_label_corruption 1 | 18.9 |
| label_systematic | identifiable | 5 | correct 2, abstain 2, wrong 1 | intrinsic_difficulty 3, training_label_corruption 2 | 15.8 |
| missing | identifiable | 5 | abstain 4, correct 1 | intrinsic_difficulty 3, silent_feature_replacement 2 | 18.8 |
| shortcut | identifiable | 5 | wrong 3, abstain 2 | concept_change 5 | 18.5 |
| concept_reverse | identifiable | 5 | correct 4, abstain 1 | concept_change 5 | 15.9 |
| concept_decouple | identifiable | 5 | abstain 3, wrong 2 | intrinsic_difficulty 4, concept_change 1 | 16.7 |
| train_feature_corruption | open_set | 5 | abstain 3, wrong 2 | intrinsic_difficulty 4, concept_change 1 | 16.9 |
| deploy_label_error | blind_spot | 5 | wrong 4, abstain 1 | concept_change 4, intrinsic_difficulty 1 | 14.2 |
| label_systematic__no_audit | unidentifiable | 5 | wrong_set 3, correct 2 | intrinsic_difficulty 3, training_label_corruption 2 | 13.9 |
| concept_reverse__no_audit | unidentifiable | 5 | overclaim 4, correct 1 | concept_change 5 | 13.5 |
| missing__no_remeasure | unidentifiable | 5 | correct 3, wrong_set 2 | intrinsic_difficulty 5 | 12.7 |
| concept_decouple__no_remeasure | unidentifiable | 5 | wrong_set 3, correct 2 | intrinsic_difficulty 5 | 12.7 |

## Repairs on the sealed final test

Mean error-rate reduction over all full-menu cases (positive is better). *Harmful*: true-slice error rose, or error elsewhere rose by over one point.

| Repair chosen by | Verifier | Applied | Harmful | True slice | Overall | Worst group |
|---|---|---|---|---|---|---|
| EMPIRICA (diagnosis, then estimate) | off | 12/50 | 2 | +1.9 pts | +0.3 pts | +1.7 pts |
| EMPIRICA (diagnosis, then estimate) | on | 0/50 | 0 | +0.0 pts | +0.0 pts | +0.0 pts |
| expert checklist, then estimate | off | 7/50 | 0 | +1.8 pts | +0.3 pts | +1.4 pts |
| expert checklist, then estimate | on | 0/50 | 0 | +0.0 pts | +0.0 pts | +0.0 pts |
| blind search (estimate over all repairs) | off | 32/50 | 9 | +2.5 pts | +0.5 pts | +2.0 pts |
| blind search (estimate over all repairs) | on | 0/50 | 0 | +0.0 pts | +0.0 pts | +0.0 pts |
| always refit on deployment slice | off | 50/50 | 20 | +2.7 pts | +0.4 pts | +2.3 pts |
| always refit on deployment slice | on | 0/50 | 0 | +0.0 pts | +0.0 pts | +0.0 pts |
| best on verification data (uncorrected) | off | 50/50 | 14 | +2.8 pts | +0.5 pts | +2.5 pts |
| best on verification data (uncorrected) | on | 0/50 | 0 | +0.0 pts | +0.0 pts | +0.0 pts |

## Checks

- Twin realism: standardised residuals of real outcomes under the true mechanism's twins have mean -0.35 and SD 1.51 (ideal 0 and 1); 88% fall within ±2.
- Cases with no confirmed slice: 0. Discovered slice overlaps the true one by more than half in 22% of faulty cases.
- False alarm rate of the 'no listed cause fits' flag on identifiable cases: 0%.
- Runtime: median 117 s per case on one core, 1.7 core-hours in total; peak memory 199 MB per worker.
