# Few deployment labels

Seeds 940–941; 27 graded cases; 16 twins kept of 64 per mechanism. Collected with code `0ab52ab6926e`, evaluated with `9d66adbc3cbc`.

Column guide. *Cause identified* and *wrong cause*: identifiable cases only. *Correctly declined*: cases where the needed experiment is unavailable. *False claims*: all graded cases in which a cause was asserted that is wrong or that the evidence could not justify. Lower is better for Brier, calibration error and cost. Intervals resample seeds.

## Diagnosis

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| EMPIRICA | 44% (33%–57%) | 0% | 67% | 0% | 0.61 | 0.25 | 16.6 |
| v0.2 decision rules | 25% (11%–43%) | 0% | 67% | 7% | 0.61 | 0.21 | 13.1 |
| engine, greedy per cost | 38% (33%–43%) | 0% | 83% | 0% | 0.66 | 0.30 | 16.5 |
| engine, budgeted sets | 38% (33%–43%) | 0% | 83% | 0% | 0.66 | 0.30 | 16.8 |
| engine, cheapest first | 44% (43%–44%) | 6% | 83% | 4% | 0.66 | 0.31 | 16.8 |
| engine, runs everything | 38% (33%–43%) | 0% | 67% | 4% | 0.62 | 0.25 | 26.7 |
| engine, random order (3 repeats) | 27% (26%–29%) | 2% | 67% | 2% | 0.70 | 0.28 | 18.6 |
| passive evidence only (always answers) | 31% (29%–33%) | 69% | 0% | 78% | 0.95 | 0.35 | 0.0 |
| expert checklist (runs everything) | 81% (78%–86%) | 19% | 0% | 41% | 0.85 | 0.28 | 26.7 |
| random forest on twins (runs everything) | 81% (71%–89%) | 19% | 0% | 41% | 0.50 | 0.18 | 26.7 |

## If the forest may decline

Same random forest, still running every experiment, but answering only above a probability threshold.

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| forest, answers above 0.5 | 75% (71%–78%) | 6% | 67% | 19% | 0.51 | 0.18 | 26.7 |
| forest, answers above 0.6 | 56% (56%–57%) | 0% | 67% | 7% | 0.51 | 0.18 | 26.7 |
| forest, answers above 0.7 | 50% (44%–57%) | 0% | 100% | 0% | 0.51 | 0.18 | 26.7 |
| forest, answers above 0.8 | 6% (0%–14%) | 0% | 100% | 0% | 0.51 | 0.18 | 26.7 |
| forest, answers above 0.9 | 0% (0%–0%) | 0% | 100% | 0% | 0.51 | 0.18 | 26.7 |

## Ablations

Columns as above. The adequacy check can only turn claims into abstentions.

| Method | Cause identified (95% CI) | Wrong cause | Correctly declined | False claims | Brier | Calib. error | Cost |
|---|---|---|---|---|---|---|---|
| full engine | 44% (33%–57%) | 0% | 67% | 0% | 0.61 | 0.25 | 16.6 |
| no decisive-test rule | 44% (33%–57%) | 0% | 67% | 0% | 0.61 | 0.25 | 16.4 |
| no adequacy check | 44% (33%–57%) | 0% | 67% | 0% | 0.58 | 0.18 | 16.3 |
| no compound stage | 44% (33%–57%) | 0% | 67% | 0% | 0.58 | 0.18 | 16.3 |
| independent likelihoods | 44% (43%–44%) | 0% | 100% | 0% | 0.58 | 0.20 | 16.3 |
| observations at full weight | 50% (44%–57%) | 6% | 67% | 4% | 0.66 | 0.27 | 16.2 |
| no intervention requirement | 50% (44%–57%) | 0% | 67% | 0% | 0.60 | 0.25 | 16.0 |

## Budget

| Budget | Cause identified | False claims | Mean cost |
|---|---|---|---|
| 8.0 | 6% | 0% | 7.9 |
| 12.0 | 19% | 0% | 11.7 |
| 16.0 | 44% | 0% | 14.0 |
| 20.0 | 44% | 0% | 16.6 |
| 24.0 | 44% | 4% | 18.0 |
| 28.0 | 44% | 7% | 19.2 |

## By scenario (EMPIRICA)

| Scenario | Family | n | Grades | Leading mechanism | Cost |
|---|---|---|---|---|---|
| intrinsic | identifiable | 2 | abstain 2 | concept_change 2 | 19.5 |
| label_random | identifiable | 2 | correct 2 | training_label_corruption 2 | 13.0 |
| label_systematic | identifiable | 2 | correct 2 | training_label_corruption 2 | 12.8 |
| covariate | identifiable | 2 | correct 1, abstain 1 | under_representation 1, none_of_the_above 1 | 16.8 |
| missing | identifiable | 1 | abstain 1 | none_of_the_above 1 | 19.0 |
| shortcut | identifiable | 2 | correct 2 | shortcut_dependence 2 | 11.8 |
| concept_reverse | identifiable | 2 | abstain 2 | concept_change 2 | 18.8 |
| concept_decouple | identifiable | 1 | abstain 1 | concept_change 1 | 20.0 |
| underfit | identifiable | 2 | abstain 2 | intrinsic_difficulty 2 | 17.2 |
| train_feature_corruption | open_set | 2 | abstain 2 | concept_change 2 | 20.0 |
| label_systematic__no_audit | unidentifiable | 2 | wrong_set 2 | concept_change 2 | 19.2 |
| concept_reverse__no_audit | unidentifiable | 2 | correct 2 | concept_change 2 | 19.2 |
| missing__no_remeasure | unidentifiable | 1 | correct 1 | concept_change 1 | 20.0 |
| concept_decouple__no_remeasure | unidentifiable | 1 | correct 1 | concept_change 1 | 20.0 |
| label_random+shortcut | compound | 2 | partial 2 | training_label_corruption 2 | 7.0 |
| covariate+missing | compound | 1 | abstain 1 | none_of_the_above 1 | 19.0 |

## Repairs on the sealed final test

Mean error-rate reduction over all full-menu cases (positive is better). *Harmful*: true-slice error rose, or error elsewhere rose by over one point.

| Repair chosen by | Verifier | Applied | Harmful | True slice | Overall | Worst group |
|---|---|---|---|---|---|---|
| EMPIRICA (diagnosis, then estimate) | off | 8/21 | 1 | +7.9 pts | +1.4 pts | +7.8 pts |
| EMPIRICA (diagnosis, then estimate) | on | 0/21 | 0 | +0.0 pts | +0.0 pts | +0.0 pts |
| expert checklist, then estimate | off | 9/21 | 0 | +8.4 pts | +1.5 pts | +8.3 pts |
| expert checklist, then estimate | on | 0/21 | 0 | +0.0 pts | +0.0 pts | +0.0 pts |
| blind search (estimate over all repairs) | off | 12/21 | 0 | +10.1 pts | +1.7 pts | +10.0 pts |
| blind search (estimate over all repairs) | on | 0/21 | 0 | +0.0 pts | +0.0 pts | +0.0 pts |
| always refit on deployment slice | off | 21/21 | 9 | +2.7 pts | +1.0 pts | +2.7 pts |
| always refit on deployment slice | on | 3/21 | 0 | +1.4 pts | +0.3 pts | +1.4 pts |
| best on verification data (uncorrected) | off | 21/21 | 5 | +10.2 pts | +1.7 pts | +10.1 pts |
| best on verification data (uncorrected) | on | 0/21 | 0 | +0.0 pts | +0.0 pts | +0.0 pts |

## Checks

- Twin realism: standardised residuals of real outcomes under the true mechanism's twins have mean 0.07 and SD 1.27 (ideal 0 and 1); 94% fall within ±2.
- Cases with no confirmed slice: 7. Discovered slice overlaps the true one by more than half in 100% of faulty cases.
- False alarm rate of the 'no listed cause fits' flag on identifiable cases: 12%.
- Runtime: median 103 s per case on one core, 0.7 core-hours in total; peak memory 154 MB per worker.
