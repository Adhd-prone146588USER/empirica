# Original faults, new seeds

Seeds 910–913; 72 graded cases; 16 twins kept of 64 per mechanism. Collected with code `0ab52ab6926e`, evaluated with `9d66adbc3cbc`.

Column guide. *Cause identified* and *wrong cause*: identifiable cases only. *Correctly declined*: cases where the needed experiment is unavailable. *False claims*: all graded cases in which a cause was asserted that is wrong or that the evidence could not justify. Lower is better for Brier, calibration error and cost. Intervals resample seeds.

## Diagnosis

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| EMPIRICA | 75% (60%–90%) | 0% | 81% | 0% | 0.32 | 0.06 | 14.3 |
| v0.2 decision rules | 72% (57%–85%) | 0% | 50% | 13% | 0.37 | 0.02 | 10.2 |
| engine, greedy per cost | 80% (65%–95%) | 0% | 81% | 0% | 0.31 | 0.05 | 13.9 |
| engine, budgeted sets | 80% (65%–95%) | 0% | 81% | 0% | 0.32 | 0.08 | 13.4 |
| engine, cheapest first | 75% (60%–90%) | 0% | 88% | 0% | 0.31 | 0.05 | 16.0 |
| engine, runs everything | 85% (75%–95%) | 0% | 88% | 3% | 0.33 | 0.07 | 26.6 |
| engine, random order (3 repeats) | 52% (42%–58%) | 0% | 83% | 0% | 0.35 | 0.08 | 17.3 |
| passive evidence only (always answers) | 70% (60%–80%) | 30% | 0% | 49% | 0.64 | 0.10 | 0.0 |
| expert checklist (runs everything) | 82% (80%–88%) | 18% | 0% | 41% | 0.79 | 0.25 | 26.6 |
| random forest on twins (runs everything) | 100% (100%–100%) | 0% | 0% | 29% | 0.35 | 0.22 | 26.6 |

## If the forest may decline

Same random forest, still running every experiment, but answering only above a probability threshold.

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| forest, answers above 0.5 | 90% (82%–98%) | 0% | 19% | 19% | 0.36 | 0.22 | 26.6 |
| forest, answers above 0.6 | 82% (75%–90%) | 0% | 38% | 15% | 0.36 | 0.22 | 26.6 |
| forest, answers above 0.7 | 65% (60%–70%) | 0% | 69% | 7% | 0.36 | 0.22 | 26.6 |
| forest, answers above 0.8 | 35% (30%–40%) | 0% | 100% | 0% | 0.36 | 0.22 | 26.6 |
| forest, answers above 0.9 | 12% (10%–18%) | 0% | 100% | 0% | 0.36 | 0.22 | 26.6 |

## Ablations

Columns as above. The adequacy check can only turn claims into abstentions.

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| full engine | 75% (60%–90%) | 0% | 81% | 0% | 0.32 | 0.06 | 14.3 |
| no decisive-test rule | 82% (72%–95%) | 0% | 62% | 9% | 0.32 | 0.06 | 13.6 |
| no adequacy check | 75% (60%–90%) | 0% | 81% | 0% | 0.32 | 0.06 | 14.3 |
| no compound stage | 75% (60%–90%) | 0% | 81% | 0% | 0.38 | 0.06 | 14.2 |
| independent likelihoods | 65% (60%–70%) | 0% | 88% | 1% | 0.38 | 0.05 | 13.2 |
| observations at full weight | 72% (60%–85%) | 0% | 81% | 0% | 0.36 | 0.10 | 14.0 |
| no intervention requirement | 80% (65%–95%) | 0% | 81% | 0% | 0.31 | 0.05 | 13.1 |

## Budget

| Budget | Cause identified | False claims | Mean cost |
|---|---|---|---|
| 8.0 | 30% | 0% | 7.6 |
| 12.0 | 35% | 0% | 10.5 |
| 16.0 | 52% | 0% | 12.6 |
| 20.0 | 75% | 0% | 14.3 |
| 24.0 | 80% | 0% | 15.2 |
| 28.0 | 82% | 3% | 15.9 |

## By scenario (EMPIRICA)

| Scenario | Family | n | Grades | Leading mechanism | Cost |
|---|---|---|---|---|---|
| none | identifiable | 4 | correct 4 | intrinsic_difficulty 4 | 16.4 |
| intrinsic | identifiable | 4 | abstain 2, correct 2 | intrinsic_difficulty 4 | 17.6 |
| label_random | identifiable | 4 | correct 4 | training_label_corruption 4 | 14.1 |
| label_systematic | identifiable | 4 | correct 4 | training_label_corruption 4 | 6.4 |
| covariate | identifiable | 4 | abstain 3, correct 1 | under_representation 4 | 17.6 |
| missing | identifiable | 4 | correct 4 | silent_feature_replacement 4 | 6.0 |
| shortcut | identifiable | 4 | correct 4 | shortcut_dependence 4 | 14.6 |
| concept_reverse | identifiable | 4 | abstain 2, correct 2 | concept_change 4 | 12.0 |
| concept_decouple | identifiable | 4 | correct 4 | concept_change 4 | 15.2 |
| underfit | identifiable | 4 | abstain 3, correct 1 | insufficient_capacity 4 | 18.4 |
| train_feature_corruption | open_set | 4 | abstain 4 | concept_change 4 | 19.6 |
| deploy_label_error | blind_spot | 4 | wrong 3, abstain 1 | concept_change 4 | 15.6 |
| label_systematic__no_audit | unidentifiable | 4 | correct 4 | training_label_corruption 4 | 12.6 |
| concept_reverse__no_audit | unidentifiable | 4 | correct 3, wrong_set 1 | concept_change 3, training_label_corruption 1 | 16.0 |
| missing__no_remeasure | unidentifiable | 4 | correct 4 | concept_change 2, silent_feature_replacement 2 | 13.2 |
| concept_decouple__no_remeasure | unidentifiable | 4 | correct 2, wrong_set 2 | concept_change 2, silent_feature_replacement 2 | 13.2 |
| label_random+shortcut | compound | 4 | partial 3, abstain 1 | training_label_corruption 3, concept_change 1 | 11.8 |
| covariate+missing | compound | 4 | abstain 3, correct 1 | silent_feature_replacement + under_representation 2, none_of_the_above 2 | 19.0 |

## Repairs on the sealed final test

Mean error-rate reduction over all full-menu cases (positive is better). *Harmful*: true-slice error rose, or error elsewhere rose by over one point.

| Repair chosen by | Verifier | Applied | Harmful | True slice | Overall | Worst group |
|---|---|---|---|---|---|---|
| EMPIRICA (diagnosis, then estimate) | off | 29/56 | 3 | +11.6 pts | +1.8 pts | +11.5 pts |
| EMPIRICA (diagnosis, then estimate) | on | 21/56 | 1 | +9.5 pts | +1.5 pts | +9.5 pts |
| expert checklist, then estimate | off | 27/56 | 3 | +11.1 pts | +1.7 pts | +11.0 pts |
| expert checklist, then estimate | on | 19/56 | 1 | +9.1 pts | +1.4 pts | +9.1 pts |
| blind search (estimate over all repairs) | off | 44/56 | 3 | +13.2 pts | +2.0 pts | +13.1 pts |
| blind search (estimate over all repairs) | on | 25/56 | 1 | +8.8 pts | +1.4 pts | +8.7 pts |
| always refit on deployment slice | off | 56/56 | 16 | +9.1 pts | +1.5 pts | +9.1 pts |
| always refit on deployment slice | on | 26/56 | 0 | +10.3 pts | +1.7 pts | +10.3 pts |
| best on verification data (uncorrected) | off | 56/56 | 3 | +14.3 pts | +2.2 pts | +14.2 pts |
| best on verification data (uncorrected) | on | 34/56 | 2 | +10.1 pts | +1.6 pts | +10.1 pts |

## Checks

- Twin realism: standardised residuals of real outcomes under the true mechanism's twins have mean 0.08 and SD 0.80 (ideal 0 and 1); 98% fall within ±2.
- Cases with no confirmed slice: 0. Discovered slice overlaps the true one by more than half in 100% of faulty cases.
- False alarm rate of the 'no listed cause fits' flag on identifiable cases: 0%.
- Runtime: median 92 s per case on one core, 1.4 core-hours in total; peak memory 155 MB per worker.
