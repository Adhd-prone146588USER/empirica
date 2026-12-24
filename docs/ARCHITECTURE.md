# Initial Architecture

```text
Benchmark generator
  ├── investigator-visible train / validation / investigation data
  └── evaluator-only hidden mechanism metadata
             │
             ▼
       Baseline trainer
             │
             ▼
       Failure scanner
             │
             ▼
       Candidate slices + statistical evidence
             │
             ▼
       (Next milestone) hypothesis engine
             │
             ▼
       (Next milestone) controlled experiment runner
             │
             ▼
       (Next milestone) repair + independent verifier
```

## Package boundaries

- `benchmark.py`: deterministic data generation and hidden ground-truth metadata.
- `discovery.py`: model-agnostic slice search and statistical ranking.
- `pipeline.py`: orchestration and JSON-serialisable run report.
- `cli.py`: command-line entry point.

The first version deliberately avoids a database, web server, agent framework, and distributed workers. Those become justified only after the core scientific loop has measurable value.
