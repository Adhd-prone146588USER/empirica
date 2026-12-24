# EMPIRICA

**An experimental engineering environment for discovering, explaining, and repairing machine-learning failures.**

EMPIRICA is being built around one research principle: a plausible explanation is not a demonstrated cause. The system must propose competing hypotheses, design discriminating experiments, preserve provenance, and validate repairs on data that was not used to choose them.

## Current status

`v0.1.0` is the research foundation, not the finished platform. It contains:

- A deterministic synthetic benchmark with known, injected failure mechanisms.
- A baseline model trained on corrupted observations.
- A transparent slice scanner that enumerates one- and two-feature threshold conjunctions, ranks elevated error rates, and controls false discoveries with Benjamini-Hochberg adjustment.
- Tests for reproducibility and discovery of the injected failure slice.

## Quickstart

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest
empirica benchmark --seed 7 --rows 12000
```

## Research question

Can a system discover hidden, systematic model failures and identify their causes through controlled experiments, while avoiding repairs that merely move errors to another population?

## Non-goals for the first milestone

- No LLM agent that invents explanations without evidence.
- No dashboard before the investigation engine works.
- No claim of causal discovery from observational correlations alone.
- No automatic production deployment.

## Roadmap

1. **Benchmark validity:** controlled failure injection, hidden ground truth, reproducible splits.
2. **Failure discovery:** slice enumeration, multiple-testing control, effect sizes, counterexamples.
3. **Hypothesis testing:** interventions that distinguish competing causes.
4. **Repair selection:** constrained repair search with held-out verification.
5. **Platform:** experiment graph, API, UI, workers, model registry and monitoring.

See [`docs/RESEARCH_CHARTER.md`](docs/RESEARCH_CHARTER.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
