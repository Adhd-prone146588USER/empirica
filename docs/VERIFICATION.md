# Release verification, 1.0.0-rc.2

This is a release-candidate verification record, not a claim of production readiness. The
`publish-rc` workflow publishes the tag only after the main-branch CI run succeeds on the exact
commit being released, the `release/1.0.0-rc.2` branch points to that same commit, and the Python
wheel and source distribution pass build checks.

## Automated release gate

| Area | Check |
|---|---|
| Python 3.11 and 3.13 | Install optional server/S3/dev dependencies, Ruff, strict mypy, full pytest suite |
| PostgreSQL 16 | Server/platform test suite on a real PostgreSQL service container |
| API contract | Generate OpenAPI on each Python version and compare parsed JSON with `docs/api/openapi.json`; numeric values are compared semantically so equivalent `365` and `365.0` encodings do not cause false drift. HTTP 422 descriptions are normalized across Python versions |
| Web | ESLint, TypeScript, Vitest, Next.js production build, generated API declaration check |
| Dependencies | `pip-audit` and production-dependency `npm audit` |
| Container platform | Validate production Compose configuration; build and start the development Compose stack; wait for health checks; run Playwright against the live API and worker; execute the backup script |
| Release artifacts | Build wheel and source distribution; run `twine check`; attach both distributions and SHA-256 checksums to the GitHub prerelease |

The release-gate suite has reported 238 Python tests passed on each supported Python version, 62
PostgreSQL platform tests passed per version, 46 web tests passed, and 4 browser tests passed.
The dependency audit reported no known vulnerabilities in auditable dependencies and zero
production npm vulnerabilities. `pip-audit` cannot audit the local `empirica-lab` project
distribution because it is not published on PyPI.

## Not verified / not claimed

- No public production deployment has been made. There is no configured production host or domain.
- The production Compose overlay is configuration-validated but has not been launched on a real host.
- Caddy has not obtained or served a real TLS certificate; DNS, firewall and HTTPS behavior remain
  deployment checks.
- S3 compatibility was tested with the `moto` emulator only, not a real cloud bucket.
- A green CI run does not establish research validity. Diagnosis remains experimental; on the real
  Adult census-row study 13 of 24 named causes were wrong or unjustified, and open-set mechanism
  identification failed on 13 of 13 cases. See the [technical report](TECHNICAL_REPORT.md).

## Reproduce the local checks

```bash
git clone https://github.com/Adhd-prone146588USER/empirica.git
cd empirica
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,server,s3]"
ruff check . && mypy && pytest -q

cd web
npm ci && npm run lint && npm run typecheck && npm test && npm run build
```

For the full container and browser checks, use the repository's GitHub Actions `ci` workflow.
For a public deployment, follow [the operations guide](OPERATIONS.md).
