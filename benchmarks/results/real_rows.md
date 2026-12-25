# Real-row track: test seeds

Seeds 600–604; 70 graded cases; 16 twins kept of 64 per mechanism. Collected with code `739857e28e65`, evaluated with `0f3015611d1e`.

Column guide. *Cause identified* and *wrong cause*: identifiable cases only. *Correctly declined*: cases where the needed experiment is unavailable. *False claims*: all graded cases in which a cause was asserted that is wrong or that the evidence could not justify. Lower is better for Brier, calibration error and cost. Intervals resample seeds.

## Diagnosis

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| EMPIRICA (budgeted sets) | 32% (10%–55%) | 10% | 55% | 18% | 0.68 | 0.28 | 12.1 |
| greedy information per cost | 32% (15%–52%) | 12% | 55% | 20% | 0.70 | 0.30 | 12.0 |
| greedy information | 38% (20%–60%) | 5% | 55% | 14% | 0.61 | 0.24 | 13.6 |
| cheapest first | 15% (2%–28%) | 5% | 55% | 14% | 0.80 | 0.37 | 12.3 |
| run everything, same inference | 35% (22%–48%) | 8% | 55% | 14% | 0.65 | 0.29 | 26.2 |
| random order (5 repeats) | 27% (19%–36%) | 6% | 57% | 15% | 0.62 | 0.23 | 14.0 |
| passive evidence only (always answers) | 42% (38%–48%) | 57% | 0% | 74% | 0.82 | 0.30 | 0.0 |
| expert checklist (runs everything) | 72% (68%–75%) | 28% | 0% | 55% | 0.77 | 0.36 | 26.2 |
| random forest on twins (runs everything) | 72% (60%–85%) | 28% | 0% | 55% | 0.46 | 0.03 | 26.2 |

## If the forest may decline (post hoc)

Same random forest, still running every experiment, but answering only above a probability threshold. Added after the main results were seen.

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| forest, answers above 0.4 | 72% (60%–85%) | 25% | 35% | 42% | 0.44 | 0.03 | 26.2 |
| forest, answers above 0.5 | 65% (50%–75%) | 15% | 55% | 28% | 0.44 | 0.03 | 26.2 |
| forest, answers above 0.6 | 55% (45%–62%) | 10% | 60% | 23% | 0.44 | 0.03 | 26.2 |
| forest, answers above 0.7 | 30% (15%–42%) | 10% | 75% | 18% | 0.44 | 0.03 | 26.2 |
| forest, answers above 0.8 | 15% (8%–22%) | 0% | 90% | 3% | 0.44 | 0.03 | 26.2 |

## Ablations

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| full engine | 32% (10%–55%) | 10% | 55% | 18% | 0.68 | 0.28 | 12.1 |
| independent likelihoods | 35% (25%–50%) | 18% | 40% | 31% | 0.68 | 0.29 | 10.7 |
| observations at full weight | 32% (15%–50%) | 5% | 60% | 14% | 0.73 | 0.41 | 11.7 |
| observations ignored | 30% (8%–52%) | 10% | 55% | 22% | 0.67 | 0.24 | 12.5 |
| no intervention requirement | 42% (30%–55%) | 18% | 55% | 23% | 0.70 | 0.29 | 11.4 |
| no 'none of the above' | 32% (10%–55%) | 10% | 55% | 18% | 0.67 | 0.28 | 11.9 |

## Budget

| Budget | Budgeted sets: identified / cost | Greedy per cost: identified / cost |
|---|---|---|
| 4.0 | 2% / 3.7 | 2% / 3.4 |
| 8.0 | 25% / 7.3 | 22% / 7.4 |
| 12.0 | 20% / 10.0 | 28% / 8.8 |
| 16.0 | 32% / 12.1 | 32% / 12.0 |
| 20.0 | 32% / 14.1 | 35% / 13.6 |
| 28.0 | 32% / 15.3 | 38% / 15.0 |

## By scenario (EMPIRICA)

| Scenario | Family | n | Grades | Leading mechanism | Cost |
|---|---|---|---|---|---|
| none | identifiable | 5 | abstain 3, correct 2 | intrinsic_difficulty 5 | 11.4 |
| intrinsic | identifiable | 5 | abstain 5 | intrinsic_difficulty 5 | 15.9 |
| label_random | identifiable | 5 | abstain 2, correct 2, wrong 1 | intrinsic_difficulty 3, training_label_corruption 2 | 8.5 |
| label_systematic | identifiable | 5 | abstain 3, wrong 1, correct 1 | training_label_corruption 2, concept_change 1, shortcut_dependence 1, none_of_the_above 1 | 12.2 |
| missing | identifiable | 5 | abstain 3, correct 2 | silent_feature_replacement 4, shortcut_dependence 1 | 11.6 |
| shortcut | identifiable | 5 | abstain 4, wrong 1 | concept_change 3, intrinsic_difficulty 2 | 14.7 |
| concept_reverse | identifiable | 5 | correct 3, abstain 2 | concept_change 4, shortcut_dependence 1 | 9.9 |
| concept_decouple | identifiable | 5 | correct 3, wrong 1, abstain 1 | concept_change 3, shortcut_dependence 2 | 13.2 |
| train_feature_corruption | open_set | 5 | wrong 3, abstain 2 | intrinsic_difficulty 4, concept_change 1 | 9.0 |
| deploy_label_error | blind_spot | 5 | abstain 4, wrong 1 | concept_change 4, shortcut_dependence 1 | 11.9 |
| label_systematic__no_audit | unidentifiable | 5 | wrong 2, correct 2, wrong_set 1 | concept_change 3, shortcut_dependence 1, none_of_the_above 1 | 11.3 |
| concept_reverse__no_audit | unidentifiable | 5 | overclaim 3, wrong_set 1, correct 1 | concept_change 4, shortcut_dependence 1 | 10.2 |
| missing__no_remeasure | unidentifiable | 5 | correct 4, wrong_set 1 | shortcut_dependence 2, concept_change 2, silent_feature_replacement 1 | 14.9 |
| concept_decouple__no_remeasure | unidentifiable | 5 | correct 4, wrong_set 1 | shortcut_dependence 2, concept_change 2, silent_feature_replacement 1 | 14.9 |

## Repairs on the sealed final test

Mean error-rate reduction over all full-menu cases (positive is better). *Harmful*: true-slice error rose, or error elsewhere rose by over one point.

| Repair chosen by | Verifier | Applied | Harmful | True slice | Overall | Worst group |
|---|---|---|---|---|---|---|
| EMPIRICA diagnosis | off | 14/50 | 2 | +3.1 pts | +0.5 pts | +3.1 pts |
| EMPIRICA diagnosis | on | 7/50 | 0 | +2.1 pts | +0.4 pts | +2.1 pts |
| expert checklist diagnosis | off | 20/50 | 3 | +6.2 pts | +1.1 pts | +5.8 pts |
| expert checklist diagnosis | on | 13/50 | 0 | +5.2 pts | +1.0 pts | +4.7 pts |
| always refit on deployment slice | off | 50/50 | 17 | +6.3 pts | +1.2 pts | +6.2 pts |
| always refit on deployment slice | on | 19/50 | 1 | +5.4 pts | +1.1 pts | +5.0 pts |
| best verified repair (tries all) | off | 50/50 | 11 | +7.3 pts | +1.4 pts | +6.9 pts |
| best verified repair (tries all) | on | 28/50 | 2 | +5.8 pts | +1.2 pts | +5.3 pts |

## Checks

- Twin realism: standardised residuals of real outcomes under the true mechanism's twins have mean 0.10 and SD 1.80 (ideal 0 and 1); 87% fall within ±2.
- Cases with no confirmed slice: 0.
- Runtime: median 101 s per case on one core, 1.6 core-hours in total.
