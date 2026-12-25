# Release verification, 1.0.0-rc.1

Run on 26 December 2026 on a two-core Linux machine, from a fresh clone and a new virtual environment.

| Check | Result |
|---|---|
| `ruff check .`, `mypy` (strict) | Pass |
| `pytest` (SQLite) | 237 passed, 1 skipped (the PyTorch family, as `torch` was not installed) |
| PyTorch family, with `torch` 2.16 | Pass, run separately |
| `pytest tests/server` on PostgreSQL 16 | 62 passed |
| Web lint, types, unit tests, build | Pass, 46 tests |
| Browser journey, real API and worker | 4 passed |
| Published report rebuilt from stored evidence | Identical |
| Production settings on PostgreSQL, installed package, standalone web server | Full investigation completed |
| Backup, loss of database and files, restore | All files and the experiment ledger intact. Same commands as the scripts, without Docker |
| `pip-audit`, `npm audit` | No known vulnerabilities |
| **Docker images, Compose start-up, HTTPS proxy** | **Not run.** Docker Hub was not reachable |
| **CI workflow** | **Not run.** It needs GitHub |
| **S3 storage** | Emulator only |

## Repeat it

```bash
git clone EMPIRICA empirica-check && cd empirica-check
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[server,s3,dev]"
export OMP_NUM_THREADS=1
ruff check . && mypy && pytest

cd web && npm ci && npm run lint && npm run typecheck && npm test && npm run build && cd ..

empirica-server migrate
empirica-server serve &
empirica-worker &
(cd web && npx playwright test)
```
