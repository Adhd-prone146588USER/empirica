# Evaluation protocol

Committed before any test-seed case was generated. Check with
`git log --follow benchmarks/PROTOCOL.md` against `code_version` in each study manifest.

## Seeds

| Purpose | Seeds | Use |
|---|---|---|
| Benchmark construction | 0–29, 900 | Fault strengths, learner capacity, response checks |
| Development | 100–103 | All engine design and every threshold |
| **Test, synthetic** | **500–507** | Reported once, not used for any choice |
| **Test, real rows** | **600–604** | Reported once; the engine was never run on real rows before |
| Validity and discovery studies | 700–739, 800–809 | No engine tuning depends on them |

## Frozen settings

16 twins kept of 64 per mechanism; support threshold 0.90; interventional Bayes factor at least 10;
observation weight 0.25; budget 16; exhaustion threshold 0.10 bits; "none of the above" prior 0.05.
Thresholds are conventional round values. Development data drove *structural* changes (local label
models, matching, the but-for test, discounting passive evidence) and the step from a Bayes factor
of 3 to 10.

## Primary questions

1. Does the engine make fewer false claims than methods that always answer, without losing most
   correct identifications?
2. Does planning lower cost relative to running every experiment, at similar accuracy?
3. Does it decline when the decisive experiment is withheld?
4. Does set planning beat greedy information-per-cost? *Development suggested little or no
   difference.*

## Known in advance

- `deploy_label_error` is a blind spot: no experiment checks deployment labels. It is shown per
  scenario and excluded from averages.
- On development seeds the engine usually *abstained* on the open-set fault instead of answering
  "none of the above", and usually abstained on strongly noisy (`intrinsic`) slices.
- Scenarios that withhold an experiment reuse the full-menu data, so they are not independent
  cases. Intervals therefore resample seeds, not cases.
