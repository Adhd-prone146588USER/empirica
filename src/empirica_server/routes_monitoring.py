"""Monitors, batches and alerts."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from empirica_server.db import Alert, Dataset, Model, Monitor, MonitorBatch, now
from empirica_server.deps import (
    Config,
    CurrentUser,
    Db,
    audit,
    check_job_quota,
    owned,
    owned_project,
)
from empirica_server.jobs import enqueue
from empirica_server.routes_data import ready_dataset
from empirica_server.schemas import (
    AlertOut,
    BatchIn,
    BatchOut,
    MonitorDetail,
    MonitorIn,
    MonitorOut,
)

router = APIRouter(tags=["monitoring"])


def _batch(db: Session, b: MonitorBatch) -> BatchOut:
    out = BatchOut.model_validate(b)
    d = db.get(Dataset, b.dataset_id)
    out.dataset_name = f"{d.name} v{d.version}" if d else "deleted dataset"
    return out


@router.get("/projects/{project_id}/monitors")
def list_monitors(project_id: str, db: Db, user: CurrentUser) -> list[MonitorOut]:
    owned_project(db, user, project_id)
    return [MonitorOut.model_validate(m) for m in db.scalars(select(Monitor).where(
        Monitor.project_id == project_id).order_by(Monitor.created_at.desc()))]


@router.post("/projects/{project_id}/monitors", status_code=201)
def create_monitor(project_id: str, body: MonitorIn, request: Request, db: Db, user: CurrentUser
                   ) -> MonitorOut:
    """Watch a model against a reference dataset. Slices found by investigations are watched
    automatically."""
    owned_project(db, user, project_id)
    m = owned(db, user, Model, body.model_id, "model")
    if m.project_id != project_id:
        raise HTTPException(422, "the model belongs to another project")
    if m.kind == "forecast":
        raise HTTPException(422, "forecasters cannot be monitored yet")
    reference = ready_dataset(db, user, body.reference_dataset_id, project_id)
    training = db.get(Dataset, m.training_dataset_id) if m.training_dataset_id else None
    if m.kind != "predictions" and training is not None and training.blob == reference.blob:
        raise HTTPException(422, "the model was trained on this data, so its error there is far "
                                 "too low to compare with; choose data it has not seen")
    row = Monitor(project_id=project_id, name=body.name, model_id=m.id,
                  reference_dataset_id=reference.id, config=body.config.model_dump())
    db.add(row)
    db.flush()
    audit(db, request, user, "monitor.created", row.id, name=body.name)
    db.commit()
    return MonitorOut.model_validate(row)


@router.get("/monitors/{monitor_id}")
def get_monitor(monitor_id: str, db: Db, user: CurrentUser) -> MonitorDetail:
    row = owned(db, user, Monitor, monitor_id, "monitor")
    batches = db.scalars(select(MonitorBatch).where(MonitorBatch.monitor_id == row.id)
                         .order_by(MonitorBatch.observed_at))
    alerts = db.scalars(select(Alert).where(Alert.monitor_id == row.id)
                        .order_by(Alert.created_at.desc()))
    return MonitorDetail(**MonitorOut.model_validate(row).model_dump(),
                         batches=[_batch(db, b) for b in batches],
                         alerts=[AlertOut.model_validate(a) for a in alerts])


@router.post("/monitors/{monitor_id}/batches", status_code=201)
def add_batch(monitor_id: str, body: BatchIn, request: Request, db: Db, user: CurrentUser,
              cfg: Config) -> BatchOut:
    """Compare a new batch with the reference. Labels are optional; drift needs none."""
    row = owned(db, user, Monitor, monitor_id, "monitor")
    d = ready_dataset(db, user, body.dataset_id, row.project_id)
    check_job_quota(db, user, cfg)
    observed = body.observed_at or now()
    if observed.tzinfo is None:
        raise HTTPException(422, "observed_at needs a time zone")
    b = MonitorBatch(monitor_id=row.id, dataset_id=d.id, observed_at=observed)
    db.add(b)
    db.flush()
    enqueue(db, project_id=row.project_id, user_id=user.id, kind="monitor_batch", subject_id=b.id)
    audit(db, request, user, "monitor.batch_added", row.id, dataset=d.id)
    db.commit()
    return _batch(db, b)


@router.get("/projects/{project_id}/alerts")
def list_alerts(project_id: str, db: Db, user: CurrentUser, open_only: bool = False
                ) -> list[AlertOut]:
    owned_project(db, user, project_id)
    query = select(Alert).where(Alert.project_id == project_id)
    if open_only:
        query = query.where(Alert.acknowledged_at.is_(None))
    return [AlertOut.model_validate(a) for a in
            db.scalars(query.order_by(Alert.created_at.desc()).limit(200))]


@router.post("/alerts/{alert_id}/acknowledge")
def acknowledge(alert_id: str, request: Request, db: Db, user: CurrentUser) -> AlertOut:
    a = owned(db, user, Alert, alert_id, "alert")
    a.acknowledged_at = a.acknowledged_at or now()
    audit(db, request, user, "alert.acknowledged", a.id)
    db.commit()
    return AlertOut.model_validate(a)
