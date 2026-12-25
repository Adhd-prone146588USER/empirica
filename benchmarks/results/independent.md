# Faults designed separately from the engine

Seeds 920–925; 73 graded cases; 16 twins kept of 64 per mechanism. Collected with code `bc686cb0cc31`, evaluated with `9d66adbc3cbc`.

Column guide. *Cause identified* and *wrong cause*: identifiable cases only. *Correctly declined*: cases where the needed experiment is unavailable. *False claims*: all graded cases in which a cause was asserted that is wrong or that the evidence could not justify. Lower is better for Brier, calibration error and cost. Intervals resample seeds.

## Diagnosis

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| EMPIRICA | 40% (32%–50%) | 0% | 72% | 1% | 0.61 | 0.22 | 16.2 |
| v0.2 decision rules | 40% (23%–55%) | 2% | 61% | 10% | 0.69 | 0.21 | 11.2 |
| engine, greedy per cost | 42% (29%–55%) | 2% | 72% | 3% | 0.64 | 0.20 | 15.3 |
| engine, budgeted sets | 44% (35%–55%) | 2% | 72% | 3% | 0.62 | 0.23 | 15.3 |
| engine, cheapest first | 37% (27%–50%) | 0% | 72% | 1% | 0.64 | 0.21 | 16.5 |
| engine, runs everything | 37% (28%–49%) | 2% | 67% | 3% | 0.56 | 0.13 | 26.5 |
| engine, random order (3 repeats) | 22% (15%–31%) | 1% | 65% | 2% | 0.63 | 0.15 | 18.6 |
| passive evidence only (always answers) | 35% (28%–41%) | 60% | 0% | 70% | 0.95 | 0.36 | 0.0 |
| expert checklist (runs everything) | 88% (85%–90%) | 12% | 0% | 37% | 0.64 | 0.19 | 26.5 |
| random forest on twins (runs everything) | 91% (84%–98%) | 9% | 0% | 36% | 0.46 | 0.21 | 26.5 |

## If the forest may decline

Same random forest, still running every experiment, but answering only above a probability threshold.

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| forest, answers above 0.5 | 63% (55%–72%) | 5% | 61% | 12% | 0.44 | 0.21 | 26.5 |
| forest, answers above 0.6 | 53% (42%–68%) | 0% | 83% | 4% | 0.44 | 0.21 | 26.5 |
| forest, answers above 0.7 | 40% (33%–48%) | 0% | 89% | 3% | 0.44 | 0.21 | 26.5 |
| forest, answers above 0.8 | 28% (15%–44%) | 0% | 100% | 0% | 0.44 | 0.21 | 26.5 |
| forest, answers above 0.9 | 12% (5%–19%) | 0% | 100% | 0% | 0.44 | 0.21 | 26.5 |

## Ablations

Columns as above. The adequacy check can only turn claims into abstentions.

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| full engine | 40% (32%–50%) | 0% | 72% | 1% | 0.61 | 0.22 | 16.2 |
| no decisive-test rule | 42% (35%–51%) | 0% | 61% | 5% | 0.61 | 0.22 | 16.1 |
| no adequacy check | 40% (32%–50%) | 0% | 72% | 1% | 0.63 | 0.22 | 16.2 |
| no compound stage | 40% (32%–50%) | 0% | 72% | 1% | 0.63 | 0.22 | 16.2 |
| independent likelihoods | 56% (46%–65%) | 2% | 78% | 1% | 0.52 | 0.15 | 14.8 |
| observations at full weight | 37% (29%–47%) | 0% | 56% | 0% | 0.60 | 0.20 | 15.8 |
| no intervention requirement | 47% (39%–53%) | 7% | 72% | 5% | 0.62 | 0.23 | 15.4 |

## Budget

| Budget | Cause identified | False claims | Mean cost |
|---|---|---|---|
| 8.0 | 16% | 0% | 7.8 |
| 12.0 | 23% | 1% | 11.1 |
| 16.0 | 33% | 0% | 14.0 |
| 20.0 | 40% | 1% | 16.2 |
| 24.0 | 40% | 1% | 17.6 |
| 28.0 | 42% | 3% | 19.0 |

## By scenario (EMPIRICA)

| Scenario | Family | n | Grades | Leading mechanism | Cost |
|---|---|---|---|---|---|
| none | identifiable | 2 | abstain 2 | concept_change 1, intrinsic_difficulty 1 | 18.2 |
| intrinsic | identifiable | 5 | abstain 5 | concept_change 3, intrinsic_difficulty 2 | 19.8 |
| label_random | identifiable | 5 | correct 3, abstain 2 | training_label_corruption 5 | 13.9 |
| label_systematic | identifiable | 5 | correct 3, abstain 2 | training_label_corruption 3, none_of_the_above 1, concept_change 1 | 12.4 |
| covariate | identifiable | 5 | correct 4, abstain 1 | under_representation 4, none_of_the_above 1 | 16.2 |
| missing | identifiable | 5 | correct 4, abstain 1 | silent_feature_replacement 4, none_of_the_above 1 | 12.3 |
| shortcut | identifiable | 4 | correct 3, abstain 1 | shortcut_dependence 4 | 17.2 |
| concept_reverse | identifiable | 4 | abstain 4 | concept_change 3, shortcut_dependence 1 | 18.5 |
| concept_decouple | identifiable | 4 | abstain 4 | shortcut_dependence 3, none_of_the_above 1 | 19.4 |
| underfit | identifiable | 4 | abstain 4 | intrinsic_difficulty 2, concept_change 1, insufficient_capacity 1 | 19.4 |
| train_feature_corruption | open_set | 4 | abstain 3, wrong 1 | concept_change 3, under_representation 1 | 18.6 |
| label_systematic__no_audit | unidentifiable | 5 | correct 3, wrong_set 2 | training_label_corruption 2, concept_change 2, shortcut_dependence 1 | 14.7 |
| concept_reverse__no_audit | unidentifiable | 4 | correct 4 | concept_change 2, training_label_corruption 1, shortcut_dependence 1 | 15.6 |
| missing__no_remeasure | unidentifiable | 5 | wrong_set 3, correct 2 | shortcut_dependence 3, concept_change 1, none_of_the_above 1 | 16.4 |
| concept_decouple__no_remeasure | unidentifiable | 4 | correct 4 | shortcut_dependence 2, concept_change 1, none_of_the_above 1 | 16.0 |
| label_random+shortcut | compound | 4 | partial 3, abstain 1 | training_label_corruption 3, concept_change 1 | 17.9 |
| covariate+missing | compound | 4 | abstain 3, partial 1 | none_of_the_above 2, silent_feature_replacement + under_representation 1, under_representation 1 | 12.6 |

## Repairs on the sealed final test

Mean error-rate reduction over all full-menu cases (positive is better). *Harmful*: true-slice error rose, or error elsewhere rose by over one point.

| Repair chosen by | Verifier | Applied | Harmful | True slice | Overall | Worst group |
|---|---|---|---|---|---|---|
| EMPIRICA (diagnosis, then estimate) | off | 39/55 | 7 | +17.9 pts | +3.0 pts | +17.8 pts |
| EMPIRICA (diagnosis, then estimate) | on | 27/55 | 2 | +13.2 pts | +2.3 pts | +13.1 pts |
| expert checklist, then estimate | off | 39/55 | 8 | +17.5 pts | +3.0 pts | +17.5 pts |
| expert checklist, then estimate | on | 28/55 | 2 | +13.2 pts | +2.3 pts | +13.1 pts |
| blind search (estimate over all repairs) | off | 51/55 | 9 | +18.7 pts | +3.2 pts | +18.6 pts |
| blind search (estimate over all repairs) | on | 32/55 | 3 | +14.1 pts | +2.5 pts | +14.0 pts |
| always refit on deployment slice | off | 55/55 | 15 | +17.7 pts | +3.0 pts | +17.6 pts |
| always refit on deployment slice | on | 31/55 | 0 | +13.7 pts | +2.4 pts | +13.7 pts |
| best on verification data (uncorrected) | off | 55/55 | 13 | +19.5 pts | +2.5 pts | +19.0 pts |
| best on verification data (uncorrected) | on | 34/55 | 3 | +14.7 pts | +2.6 pts | +14.6 pts |

## Checks

- Twin realism: standardised residuals of real outcomes under the true mechanism's twins have mean -0.06 and SD 1.34 (ideal 0 and 1); 89% fall within ±2.
- Cases with no confirmed slice: 3. Discovered slice overlaps the true one by more than half in 75% of faulty cases.
- False alarm rate of the 'no listed cause fits' flag on identifiable cases: 0%.
- Runtime: median 105 s per case on one core, 1.9 core-hours in total; peak memory 159 MB per worker.
