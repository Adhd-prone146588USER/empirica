# Developer guide

```bash
pip install -e ".[server,s3,dev]"      # add torch for the PyTorch model family
scripts/dev.sh                         # API :8000, worker, web :3000
```

## Checks

| Command | What | Time, two cores |
|---|---|---|
| `ruff check . && mypy` | Lint and strict types | seconds |
| `pytest` | Everything in Python | about 8 minutes |
| `pytest tests/server` | API, worker, sandbox | about 5 minutes |
| `cd web && npm run lint && npm run typecheck && npm test` | Web checks | under a minute |
| `cd web && npx playwright test` | Real browser against a running API and worker. Needs Chrome. Stop `npm run dev` first: both use `.next` | 3 to 10 minutes |

Set `OMP_NUM_THREADS=1`. Several processes with several threads each are much slower.

To run the platform tests on PostgreSQL, point `EMPIRICA_TEST_DATABASE_URL` at a **throwaway**
database. Its public schema is dropped before every test.

## Common changes

**An API field or route.** Edit `schemas.py` and the route, then
`empirica-server openapi docs/api/openapi.json` and `cd web && npm run types`. CI fails if either
generated file is stale. A test calls every route as a stranger and as another user, so new routes
are covered automatically if their path parameters use the existing names.

**A database column.** Edit `db.py`, then add a migration with
`alembic revision --autogenerate`. A test fails if models and migrations differ.

**A background task.** Write a function in `tasks.py` that takes a directory of input files and
returns JSON. Add how to prepare it and how to store its result to `KINDS` in `jobs.py`. Tasks run
in the sandbox and never touch the database.

**A model family.** Add a dataclass with `to_dict`, `fit` and `high_capacity` to `learner.py`, list
it in `FAMILIES` and give every setting a limit in `_LIMITS`. Settings come from users.

**A cause, experiment or repair.** See [Extending](ARCHITECTURE.md#extending). Changing the engine
invalidates the published benchmark: tune only on development seeds, then follow the
[protocol](../benchmarks/PROTOCOL.md) with new test seeds.

## Conventions

- `empirica` never imports `empirica_server`, and engine modules never import `empirica.benchmark`.
- Raise `DataError` for problems with user data. Its text is shown to users. Anything else is
  logged and shown as an internal error.
- Results that go to the interface must be plain JSON without NaN. The sandbox enforces this.
