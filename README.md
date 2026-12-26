# EMPIRICA

[![CI](https://github.com/Adhd-prone146588USER/empirica/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Adhd-prone146588USER/empirica/actions/workflows/ci.yml)

**Find out why a model fails, by experiment, and hear it when the answer is "cannot tell".**

A group of cases on which a model fails can come from wrong labels, missing data, a shortcut, a
changed world or plain noise. These look alike and need different fixes. EMPIRICA finds such a
group, copies your data once per possible cause with that fault installed, and runs the experiments
that tell the copies apart. It then names a cause or explains why it cannot, and tests a repair on
data nothing has touched.

![A finished investigation](docs/screenshots/investigation.png)

No language model or paid service is involved.

## Try it

You need Python 3.11+ and Node 22+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[server]"
scripts/dev.sh
```

Open <http://localhost:3000>, create an account and press **Create demo project**. The
[user guide](docs/USER_GUIDE.md) walks through it. With Docker: `docker compose up --build`.

Without the web application:

```bash
empirica investigate --scenario label_systematic --seed 7             # about 2 minutes
empirica investigate --scenario label_systematic__no_audit --seed 7   # the deciding test is withheld
```

## How far to trust it

Measured on test cases created after the method was fixed:

| | Generated data, faults designed separately | Faults planted in real census rows |
|---|---|---|
| Names the cause, when it can be known | 40% | 28% |
| Of the causes it names, wrong or unjustified | 1 of 22 | **13 of 24** |
| Cost, compared with running every experiment | 61% | 61% |

**On real data, treat a named cause as a lead to check, not a finding.** EMPIRICA is cautious and
economical on generated data. It is not more accurate than a random forest that may also decline, and
diagnosis did not lead to better repairs than trying them all. The part you can rely on most is the
repair check, which stopped most harmful repairs. Details are in the
[technical report](docs/TECHNICAL_REPORT.md).

This is a release candidate. It has not been used in production.

## What it covers

| | Find failures | Diagnose | Repair | Monitor |
|---|---|---|---|---|
| Tables, two outcomes, models trained here | Yes | Yes | Yes | Yes |
| Predictions from any other model, with metadata columns | Yes | No | No | Yes |
| Time-series forecasts | Failing periods | No | No | No |

Models trained here: gradient boosting, random forest, logistic regression, and a PyTorch network if
`torch` is installed. Text, image, graph and language-model evaluations go through the second row.
Their raw inputs are not analysed.

## License

EMPIRICA is licensed under the [Apache License 2.0](LICENSE).

## Documentation

| | |
|---|---|
| [User guide](docs/USER_GUIDE.md) | From upload to repair |
| [Technical report](docs/TECHNICAL_REPORT.md) | Method, results, limits |
| [Operations](docs/OPERATIONS.md) | Install, monitor, back up, and what was not verified |
| [Security](SECURITY.md) | Threat model and known limits |
| [Architecture](docs/ARCHITECTURE.md), [developer guide](docs/DEVELOPER_GUIDE.md) | How it is built and extended |
| [Evaluation protocol](benchmarks/PROTOCOL.md) | Fixed before the test data existed |
| [Related work](docs/RELATED_WORK.md), [research charter](docs/RESEARCH_CHARTER.md) | What is and is not new |
| [Release verification](docs/VERIFICATION.md) | What was run, and what was not |
| [Audit of v0.1](docs/AUDIT.md), [changelog](CHANGELOG.md) | History |

## Reproduce the results

The collected evidence is in the repository, so every table can be rebuilt in minutes:

```bash
for t in independent adult synthetic few_labels; do
  empirica report benchmarks/studies/$t --output artifacts/$t --title "$t"
done
```

Only the "evaluated with" code hash may differ from `benchmarks/results/`. To collect everything
again (about 7 core-hours, and one 4 MB public download):

```bash
empirica collect --track independent --seeds 920-925 --output artifacts/runs/independent
empirica collect --track adult --seeds 930-934 --output artifacts/runs/adult
empirica collect --track synthetic --seeds 910-913 --output artifacts/runs/synthetic
empirica collect --track independent --labels scarce --seeds 940-941 --output artifacts/runs/few_labels
empirica validity --seeds 700-719 --output artifacts/validity.json
empirica discovery --seeds 800-809 --output artifacts/discovery.json
```
