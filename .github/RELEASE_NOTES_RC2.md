# EMPIRICA 1.0.0-rc.2

This is a **release candidate**, not a production release. It is intended for evaluation and reproducibility testing.

## What is included

- Experimental failure investigation engine and CLI.
- FastAPI service, background worker, PostgreSQL persistence, and web application.
- Docker Compose development stack and a production overlay with Caddy HTTPS termination.
- Reproducible benchmark data, protocols, reports, security notes, and operational documentation.
- Python wheel and source distribution attached to this release, with SHA-256 checksums.

## Verification

The release is published automatically only after the main-branch CI workflow succeeds on the exact commit, the `release/1.0.0-rc.2` branch points to the same commit, and package/runtime versions agree.

CI covers Python 3.11 and 3.13, PostgreSQL 16, web lint/type-check/tests/build, dependency audits, Docker Compose image builds and startup, the browser journey, and the backup script. The workflow also validates the production Compose configuration. This does **not** mean the project has been deployed to a public production server.

## Research limitations — read before using

Diagnosis remains experimental:

- On the real Adult census-row study, 13 of 24 named causes were wrong or unjustified.
- Open-set mechanism identification failed on 13 of 13 cases.
- Diagnosis did not outperform a random forest that can also abstain.
- Diagnosis did not improve repair outcomes over trying all candidate repairs.
- Treat a diagnosis as a hypothesis to investigate, not an established cause. The repair verification step is the strongest demonstrated safeguard.

See [the technical report](https://github.com/Adhd-prone146588USER/empirica/blob/main/docs/TECHNICAL_REPORT.md), [verification record](https://github.com/Adhd-prone146588USER/empirica/blob/main/docs/VERIFICATION.md), and [security notes](https://github.com/Adhd-prone146588USER/empirica/blob/main/SECURITY.md).

## Install

The package is **not published on PyPI**. Download the source archive attached to this release, unpack it, then run:

```bash
python -m pip install ".[server]"
```

For the full web platform, clone this tag and follow [the operations guide](https://github.com/Adhd-prone146588USER/empirica/blob/v1.0.0-rc.2/docs/OPERATIONS.md). A production deployment requires a Linux host, a domain, and operator-managed secrets.
