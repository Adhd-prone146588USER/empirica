# Running EMPIRICA

## What was and was not verified

| Setup | Verification |
|---|---|
| API, worker and web run directly, SQLite | Complete browser journey passed in the release verification run |
| API and worker on PostgreSQL 16 | Platform test suite passed on PostgreSQL 16; backup and restore were exercised |
| S3 storage | Tested against the `moto` emulator only; no external S3 account was used |
| Docker images and Compose stack | CI builds the real images, starts the stack, waits for health checks, runs the browser journey and executes the backup script |
| Production Compose overlay | Configuration validation passes; the production overlay has not been deployed |
| Caddy, DNS and public HTTPS | Not deployed or certificate-tested on a real domain |
| Public production service | Not deployed; a real Linux host, domain and operator-managed secrets are required |

## Development

```bash
pip install -e ".[server,dev]"
scripts/dev.sh                # http://localhost:3000
```

Data goes to `artifacts/`. Delete that directory to start again.

## One machine with Docker

```bash
docker compose up --build     # http://localhost:3000
```

Five parts: PostgreSQL, a one-off migration, the API, a worker and the web application. Only the web
port is published, and only on this machine. The worker, which opens uploaded files, sits on a
network without internet access. All containers run without root rights and capabilities.

## A public server at low cost

Any Linux machine with 2 cores and 8 GB of memory is enough for a small team; an investigation
takes a few minutes of both cores. There is no paid service in the stack.

1. Point a domain at the machine and open ports 80 and 443.
2. `cp .env.example .env` and set the three required values.
3. `docker compose -f docker-compose.yml -f deploy/production.yml up -d --build`
4. Create the first account:
   `docker compose exec api empirica-server create-user you@example.org`

The server refuses to start in production with SQLite, insecure cookies or no metrics token.
Self-registration is off in production unless `EMPIRICA_ALLOW_SIGNUP=true`.

**More capacity:** `docker compose up -d --scale worker=3`, on the same machine. Workers on several
machines need a shared store: set `EMPIRICA_STORAGE=s3` with `EMPIRICA_S3_BUCKET` and, for
S3-compatible servers, `EMPIRICA_S3_ENDPOINT`. The worker then needs a route to that store.

## Without Docker

`deploy/systemd/` has units for the three processes. This is the path that was run end to end for
the release, apart from systemd itself.

```bash
python3 -m venv /opt/empirica/venv && /opt/empirica/venv/bin/pip install ".[server]"
cd web && npm ci && EMPIRICA_API_URL=http://127.0.0.1:8000 npm run build
mkdir -p /opt/empirica/web && cp -r .next/standalone/. /opt/empirica/web/
cp -r .next/static /opt/empirica/web/.next/
```

Put the settings below in `/etc/empirica.env` (readable by root only), create the `empirica` user, a
PostgreSQL database and `/var/lib/empirica`, install the units, and put any HTTPS proxy in front of
port 3000.

## Settings

Environment variables, each prefixed with `EMPIRICA_`.

| Variable | Default | Meaning |
|---|---|---|
| `ENVIRONMENT` | `development` | `production` turns on the start-up checks |
| `DATABASE_URL` | SQLite file | `postgresql+psycopg://user:password@host/name` |
| `STORAGE`, `STORAGE_PATH` | `local`, `artifacts/blobs` | Where files go |
| `SECURE_COOKIES` | `false` | Must be true behind HTTPS |
| `ALLOW_SIGNUP` | `true` | Open registration |
| `METRICS_TOKEN` | empty | Bearer token for `/metrics` |
| `MAX_UPLOAD_MB`, `MAX_ROWS`, `MAX_COLUMNS` | 50, 200000, 200 | Per file |
| `MAX_STORAGE_MB_PER_USER`, `MAX_ACTIVE_JOBS_PER_USER` | 1024, 4 | Per account |
| `JOB_TIMEOUT_SECONDS`, `JOB_MEMORY_MB` | 3600, 4096 | Per job, shared by its processes |
| `ENGINE_WORKERS` | 1 | Processes used by one investigation |
| `TRUSTED_PROXIES` | `127.0.0.1` | Whose `X-Forwarded-For` header is believed |

## Watching it

- `GET /healthz`: the process is alive. `GET /readyz`: the database answers and is migrated.
- `GET /metrics`: Prometheus format. `empirica_jobs{status="queued"}` that keeps growing means too few
  workers or none; also request counts, latency and open alerts.
- Logs are JSON lines. Every response has an `X-Request-ID` that also appears in the log and in error
  messages shown to users.

## When something fails

| Event | What happens |
|---|---|
| Worker dies | Its lease expires after a minute; another worker retries the job, twice at most |
| Job crashes or exceeds memory | Retried once, then marked failed with a reason |
| Job exceeds its time | Stopped and marked failed; not retried |
| Worker is stopped on purpose | The job goes back to the queue without losing an attempt |
| Investigation fails or is cancelled | "Retry" continues from its checkpoint |

## Backup and restore

```bash
deploy/backup.sh /srv/backups                       # prints the new directory
deploy/restore.sh /srv/backups/20260101T000000Z     # into an empty installation only
```

A backup is the database plus the stored files, with checksums. The database is copied first. Files
never change after they are written, and the worker, which removes unused ones, is paused meanwhile. Backups contain
user data, password hashes and session hashes: encrypt them and restrict access. To run it daily, add
the first line to cron. Try a restore before you need one.

## Upgrading

Back up, check out the new version, then run the same `docker compose ... up -d --build`. The
migration runs before the API and workers start. Going back to an older version means restoring
the backup.
