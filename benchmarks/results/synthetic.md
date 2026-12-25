# Synthetic track: test seeds

Seeds 500–507; 144 graded cases; 16 twins kept of 64 per mechanism. Collected with code `d19536d6489e`, evaluated with `0f3015611d1e`.

Column guide. *Cause identified* and *wrong cause*: identifiable cases only. *Correctly declined*: cases where the needed experiment is unavailable. *False claims*: all graded cases in which a cause was asserted that is wrong or that the evidence could not justify. Lower is better for Brier, calibration error and cost. Intervals resample seeds.

## Diagnosis

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| EMPIRICA (budgeted sets) | 59% (52%–65%) | 8% | 72% | 12% | 0.38 | 0.12 | 10.0 |
| greedy information per cost | 57% (49%–65%) | 9% | 69% | 13% | 0.41 | 0.16 | 9.5 |
| greedy information | 62% (51%–72%) | 2% | 69% | 7% | 0.33 | 0.09 | 11.8 |
| cheapest first | 40% (32%–48%) | 8% | 75% | 10% | 0.47 | 0.20 | 11.1 |
| run everything, same inference | 65% (55%–75%) | 5% | 62% | 12% | 0.37 | 0.15 | 26.6 |
| random order (5 repeats) | 48% (40%–55%) | 4% | 71% | 8% | 0.41 | 0.13 | 13.3 |
| passive evidence only (always answers) | 55% (46%–64%) | 45% | 0% | 56% | 0.61 | 0.21 | 0.0 |
| expert checklist (runs everything) | 76% (66%–85%) | 24% | 0% | 43% | 0.70 | 0.31 | 26.6 |
| random forest on twins (runs everything) | 84% (75%–91%) | 16% | 0% | 39% | 0.33 | 0.11 | 26.6 |

## If the forest may decline (post hoc)

Same random forest, still running every experiment, but answering only above a probability threshold. Added after the main results were seen.

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| forest, answers above 0.4 | 84% (75%–91%) | 15% | 6% | 35% | 0.29 | 0.11 | 26.6 |
| forest, answers above 0.5 | 75% (64%–85%) | 5% | 9% | 26% | 0.29 | 0.11 | 26.6 |
| forest, answers above 0.6 | 64% (55%–72%) | 4% | 38% | 18% | 0.29 | 0.11 | 26.6 |
| forest, answers above 0.7 | 51% (46%–56%) | 2% | 69% | 9% | 0.29 | 0.11 | 26.6 |
| forest, answers above 0.8 | 32% (28%–39%) | 1% | 84% | 4% | 0.29 | 0.11 | 26.6 |

## Ablations

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| full engine | 59% (52%–65%) | 8% | 72% | 12% | 0.38 | 0.12 | 10.0 |
| independent likelihoods | 64% (55%–71%) | 5% | 56% | 14% | 0.36 | 0.13 | 10.3 |
| observations at full weight | 59% (52%–65%) | 8% | 59% | 12% | 0.41 | 0.18 | 9.6 |
| observations ignored | 55% (48%–62%) | 8% | 75% | 10% | 0.39 | 0.10 | 11.0 |
| no intervention requirement | 65% (56%–75%) | 10% | 69% | 18% | 0.41 | 0.14 | 8.4 |
| no 'none of the above' | 57% (50%–65%) | 5% | 69% | 10% | 0.36 | 0.12 | 10.0 |

## Budget

| Budget | Budgeted sets: identified / cost | Greedy per cost: identified / cost |
|---|---|---|
| 4.0 | 16% / 3.6 | 16% / 3.4 |
| 8.0 | 42% / 7.0 | 40% / 6.7 |
| 12.0 | 50% / 8.9 | 52% / 8.0 |
| 16.0 | 59% / 10.0 | 57% / 9.5 |
| 20.0 | 62% / 11.2 | 62% / 10.7 |
| 28.0 | 64% / 12.1 | 64% / 12.0 |

## By scenario (EMPIRICA)

| Scenario | Family | n | Grades | Leading mechanism | Cost |
|---|---|---|---|---|---|
| none | identifiable | 8 | correct 5, abstain 3 | intrinsic_difficulty 8 | 12.1 |
| intrinsic | identifiable | 8 | abstain 8 | intrinsic_difficulty 7, concept_change 1 | 15.4 |
| label_random | identifiable | 8 | correct 6, wrong 1, abstain 1 | training_label_corruption 7, intrinsic_difficulty 1 | 6.4 |
| label_systematic | identifiable | 8 | correct 7, wrong 1 | training_label_corruption 7, concept_change 1 | 7.4 |
| covariate | identifiable | 8 | abstain 4, correct 3, wrong 1 | under_representation 6, intrinsic_difficulty 1, none_of_the_above 1 | 11.2 |
| missing | identifiable | 8 | correct 8 | silent_feature_replacement 8 | 7.6 |
| shortcut | identifiable | 8 | correct 6, abstain 2 | shortcut_dependence 7, concept_change 1 | 7.1 |
| concept_reverse | identifiable | 8 | correct 6, wrong 2 | concept_change 6, training_label_corruption 2 | 7.4 |
| concept_decouple | identifiable | 8 | correct 5, abstain 2, wrong 1 | concept_change 5, intrinsic_difficulty 2, silent_feature_replacement 1 | 10.4 |
| underfit | identifiable | 8 | abstain 7, correct 1 | intrinsic_difficulty 4, insufficient_capacity 4 | 13.7 |
| train_feature_corruption | open_set | 8 | abstain 6, wrong 2 | concept_change 4, intrinsic_difficulty 2, training_label_corruption 1, none_of_the_above 1 | 12.8 |
| deploy_label_error | blind_spot | 8 | abstain 5, wrong 3 | concept_change 7, shortcut_dependence 1 | 13.0 |
| label_systematic__no_audit | unidentifiable | 8 | correct 6, wrong 2 | concept_change 4, training_label_corruption 4 | 8.1 |
| concept_reverse__no_audit | unidentifiable | 8 | correct 6, wrong 2 | training_label_corruption 5, concept_change 3 | 9.9 |
| missing__no_remeasure | unidentifiable | 8 | correct 5, overclaim 2, wrong_set 1 | silent_feature_replacement 5, concept_change 3 | 10.5 |
| concept_decouple__no_remeasure | unidentifiable | 8 | correct 6, wrong 2 | silent_feature_replacement 5, concept_change 3 | 10.5 |
| label_random+shortcut | compound | 8 | partial 8 | training_label_corruption 8 | 7.8 |
| covariate+missing | compound | 8 | abstain 5, partial 3 | under_representation 3, none_of_the_above 3, silent_feature_replacement 2 | 11.8 |

## Repairs on the sealed final test

Mean error-rate reduction over all full-menu cases (positive is better). *Harmful*: true-slice error rose, or error elsewhere rose by over one point.

| Repair chosen by | Verifier | Applied | Harmful | True slice | Overall | Worst group |
|---|---|---|---|---|---|---|
| EMPIRICA diagnosis | off | 57/112 | 7 | +10.4 pts | +1.7 pts | +10.3 pts |
| EMPIRICA diagnosis | on | 43/112 | 0 | +10.0 pts | +1.6 pts | +9.9 pts |
| expert checklist diagnosis | off | 62/112 | 6 | +12.0 pts | +1.8 pts | +11.8 pts |
| expert checklist diagnosis | on | 44/112 | 0 | +10.4 pts | +1.7 pts | +10.3 pts |
| always refit on deployment slice | off | 112/112 | 24 | +10.9 pts | +1.8 pts | +10.9 pts |
| always refit on deployment slice | on | 59/112 | 2 | +11.4 pts | +1.9 pts | +11.4 pts |
| best verified repair (tries all) | off | 112/112 | 16 | +14.1 pts | +2.1 pts | +13.8 pts |
| best verified repair (tries all) | on | 68/112 | 1 | +12.2 pts | +2.0 pts | +12.1 pts |

## Checks

- Twin realism: standardised residuals of real outcomes under the true mechanism's twins have mean 0.03 and SD 1.05 (ideal 0 and 1); 95% fall within ±2.
- Cases with no confirmed slice: 0.
- Runtime: median 97 s per case on one core, 3.0 core-hours in total.
