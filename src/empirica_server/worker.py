"""Background worker: claims jobs from the database and runs them in the sandbox.

The database is the queue. A claim is one conditional UPDATE, so any number of workers can run
without a broker. A running job holds a lease that is renewed while it works; if a worker dies,
the lease expires and another worker retries the job, up to ``job_max_attempts``. Tasks have no
side effects until their result is committed, so a retry is always safe.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import tempfile
import threading
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import or_, select, update

from empirica_server.db import Database, Job, now
from empirica_server.garbage import collect
from empirica_server.jobs import KINDS, Context, failed, save_checkpoint
from empirica_server.logs import configure_logging
from empirica_server.sandbox import Outcome, run_task
from empirica_server.settings import Settings, get_settings
from empirica_server.storage import BlobStore, open_store

log = logging.getLogger("empirica.worker")
CLEANING_SECONDS = 3600
RETRYABLE = {"internal", "memory"}


class Worker:
    def __init__(self, db: Database, store: BlobStore, settings: Settings) -> None:
        self.db, self.store, self.settings = db, store, settings
        self.name = f"{socket.gethostname()}:{os.getpid()}"
        self.stopping = threading.Event()

    def claim(self) -> str | None:
        """Take the oldest available job, or one whose worker disappeared."""
        with self.db.session() as s:
            free = or_(Job.status == "queued",
                       (Job.status == "running") & (Job.lease_until < now()))
            for job_id in s.scalars(select(Job.id).where(free).order_by(Job.created_at).limit(5)):
                taken = s.execute(update(Job).where(Job.id == job_id, free).values(
                    status="running", worker=self.name, attempts=Job.attempts + 1,
                    lease_until=now() + timedelta(seconds=self.settings.job_lease_seconds),
                    started_at=now(), progress=None).execution_options(
                        synchronize_session=False))
                s.commit()
                if taken.rowcount == 1:  # type: ignore[attr-defined]
                    return str(job_id)
        return None

    def run_once(self) -> bool:
        """Run one job if there is one. Returns whether a job was run."""
        job_id = self.claim()
        if job_id is None:
            return False
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="empirica-") as name:
            directory = Path(name)
            try:
                outcome = self._execute(job_id, directory)
            except LookupError as exc:
                outcome = Outcome(False, None, str(exc), "data", {}, 0.0, 0.0)
            except Exception:
                log.exception("job could not be run", extra={"job_id": job_id})
                outcome = Outcome(False, None, "the job could not be started", "internal", {},
                                  0.0, 0.0)
            self._finish(job_id, outcome, directory / "out", time.monotonic() - started)
        return True

    def _execute(self, job_id: str, directory: Path) -> Outcome:
        cfg = self.settings
        with self.db.session() as s:
            job = s.get(Job, job_id)
            if job is None:
                raise LookupError("job no longer exists")
            if job.attempts > cfg.job_max_attempts:
                return Outcome(False, None, "the job kept failing and was stopped", "data", {},
                               0.0, 0.0)
            plan = KINDS[job.kind][0](Context(s, self.store, cfg), job)
            s.commit()
        for file, blob in plan.files.items():
            self.store.fetch(blob, directory / file)
        params = {**plan.params, "limits": {"max_rows": cfg.max_rows,
                                            "max_columns": cfg.max_columns}}
        state: dict[str, Any] = {"progress": None, "stop": False, "beat": 0.0}

        def beat() -> bool:
            if time.monotonic() - state["beat"] > min(5.0, cfg.job_lease_seconds / 4):
                state["beat"] = time.monotonic()
                with self.db.session() as s:
                    kept = s.execute(update(Job).where(
                        Job.id == job_id, Job.worker == self.name, Job.status == "running").values(
                            lease_until=now() + timedelta(seconds=cfg.job_lease_seconds),
                            progress=state["progress"]))
                    s.commit()
                    lost = kept.rowcount != 1  # type: ignore[attr-defined]
                    wanted = s.scalar(select(Job.cancel_requested).where(Job.id == job_id))
                    state["stop"] = lost or bool(wanted)
            return bool(state["stop"]) or self.stopping.is_set()

        def progress(payload: dict[str, Any]) -> None:
            state["progress"] = payload

        return run_task(plan.task, directory, params, timeout=cfg.job_timeout_seconds,
                        processes=cfg.engine_workers if plan.task == "investigate" else 1,
                        memory_mb=cfg.job_memory_mb, on_progress=progress, should_stop=beat)

    def _finish(self, job_id: str, outcome: Outcome, out: Path, seconds: float) -> None:
        with self.db.session() as s:
            job = s.get(Job, job_id)
            if job is None or job.worker != self.name or job.status != "running":
                log.warning("result dropped: job is no longer ours", extra={"job_id": job_id})
                return
            ctx = Context(s, self.store, self.settings)
            job.cpu_seconds, job.peak_memory_mb = outcome.cpu_seconds, outcome.peak_memory_mb
            shutting_down = outcome.error_kind == "cancelled" and not job.cancel_requested
            retry = shutting_down or (outcome.error_kind in RETRYABLE
                                      and job.attempts < self.settings.job_max_attempts)
            if outcome.ok and outcome.result is not None:
                try:
                    KINDS[job.kind][1](ctx, job, outcome.result, out)
                    job.status, job.error, job.finished_at = "succeeded", None, now()
                except LookupError as exc:  # the subject was deleted meanwhile
                    s.rollback()
                    job.status, job.error, job.finished_at = "failed", str(exc), now()
                except Exception:  # never leave the job or its subject hanging
                    s.rollback()
                    log.exception("result could not be stored", extra={"job_id": job_id})
                    failed(ctx, job, Outcome(False, None, "the result could not be stored",
                                             "data", {}, 0.0, 0.0))
                    job.status, job.finished_at = "failed", now()
                    job.error = "the result could not be stored"
            elif retry:
                save_checkpoint(ctx, job, out)
                job.status, job.worker, job.lease_until = "queued", None, None
                if shutting_down:
                    job.attempts -= 1
            else:
                save_checkpoint(ctx, job, out)
                failed(ctx, job, outcome)
                job.status = "cancelled" if outcome.error_kind == "cancelled" else "failed"
                job.error, job.finished_at = outcome.error, now()
            s.commit()
            log.info("job finished", extra={
                "job_id": job_id, "job_kind": job.kind, "status": job.status,
                "seconds": round(seconds, 2), "cpu_seconds": round(outcome.cpu_seconds, 2),
                "peak_memory_mb": round(outcome.peak_memory_mb), "error_kind": outcome.error_kind,
                "stderr": outcome.detail.get("stderr", "")[-2000:]})

    def run_forever(self) -> None:
        log.info("worker started", extra={"worker": self.name})
        cleaned = time.monotonic()
        while not self.stopping.is_set():
            try:
                if time.monotonic() - cleaned > CLEANING_SECONDS:
                    cleaned = time.monotonic()
                    with self.db.session() as s:
                        collect(s, self.store)
                busy = self.run_once()
            except Exception:
                log.exception("worker loop error")
                busy = False
            if not busy:
                self.stopping.wait(self.settings.worker_poll_seconds)
        log.info("worker stopped", extra={"worker": self.name})


def main() -> None:
    settings = get_settings()
    configure_logging(settings)
    worker = Worker(Database(settings.database_url), open_store(settings), settings)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: worker.stopping.set())
    worker.run_forever()


if __name__ == "__main__":
    main()
