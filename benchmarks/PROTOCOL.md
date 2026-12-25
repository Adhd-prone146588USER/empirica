# Evaluation protocol, v1

Committed before any test case below was generated. Check with
`git log --follow benchmarks/PROTOCOL.md` against `code_version` in each study manifest. The v0.2
protocol and data are at tag `v0.2.0`; that data was used to design v1, so it is development data
now and is not reported as evidence for v1.

## Seeds

| Purpose | Track | Seeds |
|---|---|---|
| Benchmark construction | all | 0-29, 900 |
| Development (all engine changes and thresholds) | synthetic, housing | 100-111, 500-507, 600-611 |
| **Test: independently designed faults** | independent | **920-925** |
| **Test: new real dataset** | adult | **930-934** |
| **Test: original faults, new seeds** | synthetic | **910-913** |
| **Test: few deployment labels** | independent, `--labels scarce` | **940-941** |
| Benchmark validity, slice discovery | synthetic | 700-719, 800-809 |

Run order is the order of the table, so if time runs out the original faults are cut first, not the
harder tracks. Every collected case is reported.

**Independent track.** The populations and fault implementations were written by a separate agent
that was told the meaning of each fault but not how the engine simulates or tests it, and was asked
not to read the engine. It is separation of roles, not an outside team. The engine has not been run
on it.

**Adult track.** Real rows from UCI Adult with injected faults. Before freezing, only the size of
each fault's effect on the model's error was measured. The engine has not been run on it.

## Frozen settings

The defaults in the committed code: greedy information gain, budget 20, 16 twins kept of 64 per
cause, support threshold 0.90, interventional Bayes factor at least 10, decisive separation 3
standard deviations, adequacy level 0.05, observation weight 0.25, "none of the above" prior 0.05.

## Questions fixed in advance

1. **False claims.** On the independent and adult tracks, is the false-claim rate at most 10%, and
   lower than with the v0.2 decision rules on the same evidence?
2. **Identification.** What share of identifiable causes is named? *Expected to be lower than on
   synthetic data: development gave 80% synthetic, 47% housing (two seeds each).*
3. **Baselines.** Does the engine beat a random forest on the same twins that may decline, at equal
   or lower false-claim rate? *Development suggests a similar trade-off at about half the
   experiment cost, not better accuracy.*
4. **Planning.** Is it cheaper than running everything at similar accuracy? Does greedy differ from
   greedy per cost? *Expected: no difference between those two.*
5. **Repair.** Does diagnosis-guided choice beat a blind search ranked by the same estimates, with
   plenty of labels and with few? *Unknown; v0.2 found no advantage.*
6. **Open-set and compound causes.** *Expected to be weak: development gave no correct open-set
   flag and no full compound.*

## Known in advance

- `deploy_label_error` is a blind spot: no experiment checks deployment labels. It is shown per
  scenario and excluded from averages.
- On adult, three faults raise the error of the affected slice by only about 3 points, so results
  are also given for faults that raise it by at least 5 points.
- Scenarios that withhold an experiment reuse the full-menu data, so they are not independent
  cases. Intervals therefore resample seeds. With 4 to 6 seeds these intervals are rough.

## Deviations after freezing

- **Engine code changed after freezing, before any adult, synthetic or few-label case was
  collected** (36 of 78 independent cases were done). An outside review found that the repair
  verifier built an empty audit group for a yes/no column that is mostly 1. Empty groups are now
  avoided. The same commit adds a pre-screen for data wider than 60 features and stricter reading of
  CSV files, neither of which the benchmark uses. On all 15 test populations, old and new code gave
  the same slices; audit groups were identical on the independent and synthetic tracks and differed
  in one group on adult. Diagnosis code did not change.
- **Few-label study, after 5 of 26 cases:** collection stopped because a discovered slice contained
  only values that the fault itself had written, so the benchmark could not draw new training rows
  there. Such a case is now recorded and counted with those in which no slice was found. Benchmark
  code only.
