# Changelog

## 1.0.0-rc.2 (release candidate, not yet used in production)

- Added the Apache License 2.0 using SPDX package metadata.
- Fixed strict NumPy typing and normalized the generated OpenAPI 422 description across Python versions.
- Aligned the Python runtime, package metadata and checked-in OpenAPI version at 1.0.0-rc.2.
- Corrected the PostgreSQL service health-check configuration in GitHub Actions.
- Added an exact-commit release gate: successful main-branch CI, matching release branch, validated wheel/source distribution, and an automatically published GitHub prerelease.
- CI covers Python 3.11/3.13, PostgreSQL 16, web checks, dependency audits, Docker Compose startup, browser tests and the backup smoke test. See [release verification](docs/VERIFICATION.md).

## 1.0.0-rc.1 (release candidate, not yet used in production)

### Engine
- **Fixed premature stopping.** A cause is no longer named while an untried experiment could still
  separate it from a rival. In v0.2, look-alike causes were confused this way.
- **Fit check.** If the results do not look like the leading cause's predictions, no cause is named.
- **Compound causes.** When no single cause fits, pairs of causes are simulated.
- Investigations can pause for measurements by people and resume from a checkpoint.
- Repairs are ranked by an estimate and verified with a shared error budget.
- New model families: random forest, logistic regression and PyTorch MLP.
- Reading of untrusted tables, classification reports, monitoring, and backtests for time series.
- **Corrected:** in v0.2 the live engine used a different planning policy (information per cost) from
  the one that was benchmarked and documented (budgeted sets). There is now a single default, used
  by both.

### Benchmark
- Faults and populations designed by a separate author without access to the engine's logic.
- A second real dataset (UCI Adult), a study with few deployment labels, and comparison with the
  v0.2 rules. New protocol and new test seeds.

### Platform (new)
- Web application, HTTP API, background workers, PostgreSQL, file storage, accounts and API keys.
- Demo project, exportable reports, metrics, structured logs, backup and restore scripts.

### Known limitations
- **Diagnosis is not yet reliable on real data:** 13 of 24 causes named on real census rows with
  planted faults were wrong or unjustified. The interface says so next to every verdict.
- Container images have not been built with their real base images. See `docs/OPERATIONS.md`.
- Diagnosis covers tabular binary classification only.
- See the technical report for accuracy, and `SECURITY.md` for security limits.

## 0.2.0
Twin-based investigation engine, benchmark, audit and technical report.

## 0.1.0
Initial prototype.
