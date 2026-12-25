# Architecture

```text
 benchmark/                         engine (never imports benchmark/)
 ┌──────────────────────┐          ┌───────────────────────────────────────────────┐
 │ generator / realdata │          │ discovery      search half → confirm half     │
 │   World (hidden)     │  Site    │      │ confirmed slice                        │
 │   Environment ───────┼─────────▶│ experiments    one implementation, run on ... │
 │   SealedTruth ───┐   │          │      ├── the real Site ──▶ observed outcomes  │
 └──────────────────┼───┘          │ twin └── simulated Sites ▶ predicted outcomes │
                    │              │ inference      joint posterior, information   │
                    │              │ planner        choose next, or stop and say why│
                    │              │ investigation  orchestrate + ledger           │
                    │              │ repair         propose → independent verifier │
                    ▼              └───────────────────────┬───────────────────────┘
        benchmark/evaluate ◀───── visible results ─────────┘
        (the only place truth and results meet)
```

## The key decision

`types.Site` is a small protocol: readable data plus three purchasable measurements (audit training
labels, re-measure deployment features, collect training rows). The real system and each simulated
twin both implement it. An experiment is one function of a `Workbench` bound to a `Site`, so the
predicted outcome distribution and the observed outcome come from *the same code*. No separately
maintained table of expected effects can drift out of date.

## Modules

| Module | Responsibility |
|---|---|
| `types` | `Slice`, `SiteData`, the `Site` protocol |
| `learner` | The model under investigation (histogram gradient boosting) |
| `discovery` | Slice search on one split; Fisher + Holm confirmation on another |
| `hypotheses` | Mechanisms, claims, documented predictions (never read by inference) |
| `experiments` | Interventions with controls, costs and confidence intervals |
| `twin` | Case-matched counterfactual worlds per mechanism |
| `inference` | Joint Student-t outcome model, posterior, mutual information |
| `planner` | Experiment choice, support rule, stopping reasons |
| `ledger` | Hash-chained experiment records |
| `investigation` | One live investigation, start to finish |
| `repair` | Diagnosis-to-repair mapping; verifier on untouched data |
| `benchmark.generator` | Synthetic populations, faults, metered `Environment`, sealed truth |
| `benchmark.realdata` | Faults installed in real census rows |
| `benchmark.study` | Collect expensive evidence once per case |
| `benchmark.evaluate` | Replay policies on identical evidence; grade against truth |
| `benchmark.validity`, `.discovery_study`, `.report` | Benchmark checks, discovery comparison, reports |
| `legacy_discovery`, `benchmark.legacy` | v0.1 code, kept only for the audit and as a baseline |

## Isolation of ground truth

- Engine modules do not import `benchmark`; a test parses their syntax trees to enforce it.
- `Environment` holds hidden state in closures, not attributes; a test lists its attributes.
- Changing the sealed truth leaves the ledger hash bit-identical (tested).
- Studies write investigator-visible and sealed data to separate files, joined only in `evaluate`.

This prevents accidents. Python cannot stop deliberately hostile code in the same process.

## Data partitions

| Split | Used by |
|---|---|
| train | the model under investigation |
| search | slice search only |
| experiment | slice confirmation, all experiments, repair fitting |
| verification | the repair verifier only |
| final | the evaluator only |

## Extending

- **New mechanism:** add it to `hypotheses`, install it in `TwinSite` (including the variant with
  the fault left out), add a `Fault` to the generator and a scenario. The test suite compares the
  documented predictions with simulation.
- **New experiment:** add one function and one `ExperimentSpec`. Prediction, planning and logging
  need no changes. Set enumeration in the planner is exponential in menu size; beyond about 12
  experiments it needs a heuristic search.
- **Another learner or data type:** `learner.fit` is the only place a model is built. Images or
  text would also need a new slice language and new twins.

## Deliberately not built

Database, web API, job queue, dashboard, agent framework, LLM calls. Two cores and flat files are
enough for the current workload, and none of these would make a conclusion more trustworthy.
