# EMPIRICA

**Find out why a model fails, by experiment, and say so when you can't tell.**

A failing subgroup can come from bad labels, missing data, a shortcut feature, a changed world, or
plain noise. These look alike and need different fixes. EMPIRICA:

1. **finds** a subgroup with elevated error and confirms it on fresh data;
2. **simulates** your dataset with each possible fault installed, to predict what each experiment
   would show;
3. **runs** the experiments that best separate the explanations for their cost;
4. **concludes** with a supported cause, or a reason it cannot name one and what would settle it;
5. **checks** a proposed repair on untouched data, rejecting it if other groups are harmed.

Every experiment goes into a tamper-evident ledger. No LLM is involved.

## Status: research prototype (v0.2)

On held-out test seeds:

| | Synthetic data | Faults in real census rows |
|---|---|---|
| Cause correctly identified | 59% | 32% |
| False claims (best always-answer baseline) | 12% (39%) | 18% (55%) |
| Experiment cost, relative to running everything | 38% | 46% |

It is cautious and economical, **not more accurate** than a random forest that may also decline,
and trying every repair fixed more error than repairing from the diagnosis. Read the
[technical report](docs/TECHNICAL_REPORT.md) before relying on it.

## Install

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest                             # about 6 minutes on two cores
```

## Try it

```bash
empirica investigate --scenario label_systematic --seed 7             # about 2 minutes
empirica investigate --scenario label_systematic__no_audit --seed 7   # the deciding test is withheld
```

## Reproduce the results

The collected evidence is in the repository, so the reports can be rebuilt without rerunning it:

```bash
empirica report benchmarks/studies/synthetic --output artifacts/synthetic --title "Synthetic track: test seeds"
empirica report benchmarks/studies/real_rows --output artifacts/real_rows --title "Real-row track: test seeds"
```

The rebuilt files match `benchmarks/results/` except for the "evaluated with" code hash, which
changes with any source edit.

To recollect everything (about 5 core-hours; `--real` downloads a 1.4 MB public file):

```bash
empirica collect --seeds 500-507 --output artifacts/runs/synthetic
empirica collect --seeds 600-604 --real --output artifacts/runs/real_rows
empirica validity --seeds 700-739 --output artifacts/validity.json
empirica discovery --seeds 800-809 --output artifacts/discovery.json
python scripts/check_equivalence.py artifacts/equivalence.json
python scripts/audit_v01.py
```

## Documentation

- [Technical report](docs/TECHNICAL_REPORT.md): algorithm, assumptions, results, limits
- [Related work](docs/RELATED_WORK.md): what is and is not new
- [Audit of v0.1](docs/AUDIT.md)
- [Architecture](docs/ARCHITECTURE.md) and how to extend it
- [Research charter](docs/RESEARCH_CHARTER.md) and [evaluation protocol](benchmarks/PROTOCOL.md)
