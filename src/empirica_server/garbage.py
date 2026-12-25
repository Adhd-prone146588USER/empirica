"""Remove stored files that nothing refers to any more.

Files are shared by digest between datasets, projects and users, so deleting a row cannot delete
its file directly. A file is removed only if no row refers to it and it was last written more than
``GRACE`` ago; a file being uploaded right now is therefore never at risk.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from empirica_server.db import Dataset, Investigation, Measurement, Model, now
from empirica_server.storage import BlobStore

GRACE = timedelta(hours=24)


def referenced(db: Session) -> set[str]:
    columns = (Dataset.blob, Dataset.demo_answers, Investigation.checkpoint, Measurement.answer,
               Measurement.template)
    keys = {k for c in columns for k in db.scalars(select(c).where(c.is_not(None))) if k}
    specs: list[dict[str, Any]] = list(db.scalars(select(Model.spec)))
    keys |= {spec["acquired"] for spec in specs if spec.get("acquired")}
    return keys


def collect(db: Session, store: BlobStore, grace: timedelta = GRACE) -> int:
    """Delete unreferenced files and return how many."""
    # Listed first: a file stored after this point is not even considered.
    old = store.older_than(now() - grace)
    kept, removed = referenced(db), 0
    for key in old:
        if key not in kept:
            store.delete(key)
            removed += 1
    return removed
