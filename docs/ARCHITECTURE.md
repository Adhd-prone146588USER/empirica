# Architecture

```text
 browser ──▶ web (Next.js) ──▶ API (FastAPI) ──▶ PostgreSQL ◀── worker(s)
                                    │            also the job queue   │
                                    └──▶ file store (by SHA-256) ◀────┤
                                                                      ▼
                                                     child process with hard limits:
                                                     parses files, trains models, runs the engine
```

Two Python packages. `empirica` is the engine: a library and command line without any server
dependency. `empirica_server` adds accounts, storage and jobs. The web application only talks to
the API.

## Platform decisions

- **The database is the queue.** A worker claims a job with one conditional update and renews a lease
  while it works. That removes a message broker from the deployment. It suits minutes-long jobs, not
  thousands per second.
- **The API never opens an uploaded file.** Files are parsed, models trained and investigations run in
  a child process without database access. See [SECURITY](../SECURITY.md).
- **Investigations pause for people.** When an experiment needs a measurement, the engine raises
  `MeasurementRequired`. The state is saved, and the run continues from there once an answer
  arrives, possibly days later. Rejected answers are asked for again.
- **Files are immutable and named by content.** Every result can name exactly the data it used.
- **Models are recipes.** A model is a training file plus validated settings, and is retrained when
  needed. Nothing executable is ever stored.

| Module of `empirica_server` | Responsibility |
|---|---|
| `app`, `limits`, `deps`, `routes_*`, `schemas` | HTTP, authentication, ownership, contracts |
| `db`, `migrations` | Tables and their history |
| `jobs` | What each kind of job needs and what its result changes |
| `worker`, `sandbox`, `tasks` | Claim, isolate, compute |
| `storage`, `garbage` | Files on disk or S3; removal of unused ones |
| `report`, `demo`, `manage`, `logs`, `settings`, `security` | Export, demo project, operator commands, support |

## The engine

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
| `learner`, `torch_models` | Model families: boosting, forest, logistic regression, PyTorch MLP |
| `tabular`, `metrics` | Untrusted CSV to matrices; classification reports |
| `monitoring`, `timeseries` | Drift and error alerts; backtests and failing periods |
| `discovery` | Slice search on one split; Fisher + Holm confirmation on another |
| `hypotheses` | Mechanisms, claims, documented predictions (never read by inference) |
| `experiments` | Interventions with controls, costs and confidence intervals |
| `twin` | Case-matched counterfactual worlds per mechanism, or pair of mechanisms |
| `inference` | Joint Student-t outcome model, posterior, mutual information, fit check |
| `planner` | Experiment choice, support rule, stopping reasons |
| `ledger` | Hash-chained experiment records |
| `investigation` | One investigation, resumable from a checkpoint |
| `repair` | Diagnosis-to-repair mapping; verifier on untouched data |
| `benchmark.generator` | Synthetic populations, faults, metered `Environment`, sealed truth |
| `benchmark.realdata` | Faults installed in real rows (California housing, UCI Adult) |
| `benchmark.independent` | Populations and faults designed without knowledge of the engine |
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
- **Another data type:** images or text need a slice language and twins of their own. Until then they
  are supported through predictions plus metadata.

## Not built

Teams and roles, e-mail, a plug-in system for user code, and automatic scaling. Diagnosis for
regression, multi-class targets, time series, text, images and graphs.
