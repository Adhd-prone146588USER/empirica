"""Investigations, measurements, repairs and reports."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from empirica.repair import REPAIRS
from empirica_server import demo
from empirica_server.db import (
    Dataset,
    Experiment,
    Investigation,
    Job,
    Measurement,
    Model,
    Repair,
    User,
    now,
)
from empirica_server.deps import (
    Config,
    CurrentUser,
    Db,
    Store,
    audit,
    check_job_quota,
    check_storage_quota,
    owned,
    owned_project,
)
from empirica_server.jobs import acquired_blob, chosen_slice, enqueue, ledger_intact, next_trial
from empirica_server.report import markdown_report
from empirica_server.routes_data import next_version, ready_dataset
from empirica_server.schemas import (
    ExperimentListItem,
    ExperimentOut,
    InvestigationDetail,
    InvestigationIn,
    InvestigationOut,
    JobOut,
    MeasurementOut,
    ModelOut,
    RepairIn,
    RepairOut,
    StartIn,
)
from empirica_server.storage import TooLarge

router = APIRouter()


def _out(i: Investigation) -> InvestigationOut:
    out = InvestigationOut.model_validate(i)
    if i.conclusion:
        out.verdict, out.leading = i.conclusion["verdict"], i.conclusion["leading"]
    if i.slice_index is not None and i.discovery:
        out.slice_description = i.discovery["findings"][i.slice_index]["description"]
    return out


def _measurement(db: Session, m: Measurement, i: Investigation) -> MeasurementOut:
    out = MeasurementOut.model_validate(m)
    out.demo_available = m.status == "open" and demo.answers_available(db, i)
    return out


@router.get("/projects/{project_id}/investigations", tags=["investigations"])
def list_investigations(project_id: str, db: Db, user: CurrentUser) -> list[InvestigationOut]:
    owned_project(db, user, project_id)
    return [_out(i) for i in db.scalars(select(Investigation).where(
        Investigation.project_id == project_id).order_by(Investigation.created_at.desc()))]


@router.post("/projects/{project_id}/investigations", status_code=201, tags=["investigations"])
def create_investigation(project_id: str, body: InvestigationIn, request: Request, db: Db,
                         user: CurrentUser, cfg: Config) -> InvestigationOut:
    """Open an investigation. Discovery of failing slices starts immediately."""
    owned_project(db, user, project_id)
    m = owned(db, user, Model, body.model_id, "model")
    if m.project_id != project_id:
        raise HTTPException(422, "the model belongs to another project")
    if m.kind not in ("recipe", "predictions"):
        raise HTTPException(422, f"{m.kind} models do not support discovery")
    if m.status != "ready":
        raise HTTPException(409, "the model is not ready")
    d = ready_dataset(db, user, body.deployment_dataset_id, project_id)
    check_job_quota(db, user, cfg)
    i = Investigation(project_id=project_id, name=body.name, model_id=m.id,
                      deployment_dataset_id=d.id)
    db.add(i)
    db.flush()
    enqueue(db, project_id=project_id, user_id=user.id, kind="discover", subject_id=i.id)
    audit(db, request, user, "investigation.created", i.id, name=body.name)
    db.commit()
    return _out(i)


@router.get("/investigations/{investigation_id}", tags=["investigations"])
def get_investigation(investigation_id: str, db: Db, user: CurrentUser) -> InvestigationDetail:
    i = owned(db, user, Investigation, investigation_id, "investigation")
    experiments = db.scalars(select(Experiment).where(Experiment.investigation_id == i.id)
                             .order_by(Experiment.sequence))
    measurements = db.scalars(select(Measurement).where(Measurement.investigation_id == i.id)
                              .order_by(Measurement.created_at))
    job = db.scalar(select(Job).where(Job.subject_id == i.id)
                    .order_by(Job.created_at.desc()).limit(1))
    return InvestigationDetail(
        **_out(i).model_dump(), discovery=i.discovery, conclusion=i.conclusion,
        experiments=[ExperimentOut.model_validate(e) for e in experiments],
        measurements=[_measurement(db, m, i) for m in measurements],
        job=JobOut.model_validate(job) if job else None,
        ledger_intact=ledger_intact(db, i) if i.status == "completed" else None,
        next_trial=next_trial(db, i))


def _move(db: Session, i: Investigation, to: str) -> None:
    """Change the status only if it is still what this request saw.

    Two simultaneous requests can both pass the checks above; only one wins this update.
    """
    moved = db.execute(update(Investigation).where(
        Investigation.id == i.id, Investigation.status == i.status).values(
            status=to, error=None).execution_options(synchronize_session=False))
    if moved.rowcount != 1:  # type: ignore[attr-defined]
        db.rollback()
        raise HTTPException(409, "the investigation has just changed; reload and try again")
    db.refresh(i, ["status", "error"])


def _run(db: Session, cfg: Config, user: User, i: Investigation) -> None:
    check_job_quota(db, user, cfg)
    _move(db, i, "queued")
    enqueue(db, project_id=i.project_id, user_id=user.id, kind="investigate", subject_id=i.id)


@router.post("/investigations/{investigation_id}/start", tags=["investigations"])
def start(investigation_id: str, body: StartIn, request: Request, db: Db, user: CurrentUser,
          cfg: Config) -> InvestigationOut:
    """Choose a discovered slice and start testing explanations for it."""
    i = owned(db, user, Investigation, investigation_id, "investigation")
    if i.status != "slices_ready" or not i.discovery:
        raise HTTPException(409, f"cannot start an investigation that is {i.status}")
    m = db.get(Model, i.model_id)
    if m is None or m.kind != "recipe":
        raise HTTPException(422, "diagnosis needs a model that can be retrained here; this one "
                                 "supports discovery only")
    findings = i.discovery["findings"]
    if body.slice_index >= len(findings):
        raise HTTPException(422, "there is no slice with that index")
    if not findings[body.slice_index]["confirmed"]:
        raise HTTPException(422, "that slice was not confirmed on fresh data")
    i.slice_index, i.config = body.slice_index, body.model_dump(exclude={"slice_index"})
    _run(db, cfg, user, i)
    audit(db, request, user, "investigation.started", i.id, **i.config)
    db.commit()
    return _out(i)


@router.post("/investigations/{investigation_id}/retry", tags=["investigations"])
def retry(investigation_id: str, request: Request, db: Db, user: CurrentUser, cfg: Config
          ) -> InvestigationOut:
    """Run a failed or cancelled investigation again. Finished simulations are reused."""
    i = owned(db, user, Investigation, investigation_id, "investigation")
    if i.status not in ("failed", "cancelled"):
        raise HTTPException(409, f"cannot retry an investigation that is {i.status}")
    if i.slice_index is None:
        check_job_quota(db, user, cfg)
        _move(db, i, "discovering")
        enqueue(db, project_id=i.project_id, user_id=user.id, kind="discover", subject_id=i.id)
    else:
        _run(db, cfg, user, i)
    audit(db, request, user, "investigation.retried", i.id)
    db.commit()
    return _out(i)


def _open_measurement(db: Session, user: User, measurement_id: str
                      ) -> tuple[Measurement, Investigation]:
    m = db.get(Measurement, measurement_id)
    if m is None:
        raise HTTPException(404, "measurement not found")
    i = owned(db, user, Investigation, m.investigation_id, "measurement")
    if m.status != "open" or i.status != "awaiting_measurement":
        raise HTTPException(409, "this measurement is no longer needed")
    return m, i


@router.get("/measurements/{measurement_id}/template.csv", tags=["measurements"])
def template(measurement_id: str, db: Db, user: CurrentUser, store: Store) -> Response:
    """The rows to measure, with empty columns to fill in. Recorded labels are left out so they
    cannot influence the annotator."""
    m = db.get(Measurement, measurement_id)
    if m is None or m.template is None:
        raise HTTPException(404, "measurement not found")
    owned(db, user, Investigation, m.investigation_id, "measurement")
    return Response(store.read(m.template), media_type="text/csv", headers={
        "content-disposition": f'attachment; filename="{m.experiment}-{m.id[:8]}.csv"'})


@router.post("/measurements/{measurement_id}/answer", tags=["measurements"])
def answer(measurement_id: str, request: Request, db: Db, user: CurrentUser, cfg: Config,
           store: Store, file: Annotated[UploadFile, File()]) -> InvestigationOut:
    """Supply a completed template. The investigation resumes where it stopped."""
    m, i = _open_measurement(db, user, measurement_id)
    left = check_storage_quota(db, user, cfg)
    try:
        m.answer, m.answer_bytes = store.put(file.file, min(cfg.max_upload_mb << 20, left))
    except TooLarge as exc:
        raise HTTPException(413, f"file is {exc}") from exc
    m.status, m.answered_at = "submitted", now()
    _run(db, cfg, user, i)
    audit(db, request, user, "measurement.submitted", m.id, experiment=m.experiment,
          sha256=m.answer)
    db.commit()
    return _out(i)


@router.post("/measurements/{measurement_id}/decline", tags=["measurements"])
def decline(measurement_id: str, request: Request, db: Db, user: CurrentUser, cfg: Config
            ) -> InvestigationOut:
    """Say that nobody can supply this. The investigation continues without it."""
    m, i = _open_measurement(db, user, measurement_id)
    m.status, m.answered_at = "declined", now()
    _run(db, cfg, user, i)
    audit(db, request, user, "measurement.declined", m.id, experiment=m.experiment)
    db.commit()
    return _out(i)


@router.post("/measurements/{measurement_id}/demo-answer", tags=["measurements"])
def demo_answer(measurement_id: str, request: Request, db: Db, user: CurrentUser, cfg: Config,
                store: Store) -> InvestigationOut:
    """Demo projects only: fill in the answer from the synthetic ground truth."""
    m, i = _open_measurement(db, user, measurement_id)
    if not demo.answers_available(db, i):
        raise HTTPException(422, "only demo projects have ready-made answers")
    m.answer = demo.answer(db, store, i, m, chosen_slice(i))
    m.status, m.answered_at = "submitted", now()
    _run(db, cfg, user, i)
    audit(db, request, user, "measurement.demo_answer", m.id, experiment=m.experiment)
    db.commit()
    return _out(i)


@router.get("/projects/{project_id}/experiments", tags=["experiments"])
def list_experiments(project_id: str, db: Db, user: CurrentUser, limit: int = 200
                     ) -> list[ExperimentListItem]:
    """Every experiment in a project, newest first."""
    owned_project(db, user, project_id)
    rows = db.execute(select(Experiment, Investigation.name).join(
        Investigation, Investigation.id == Experiment.investigation_id).where(
            Investigation.project_id == project_id).order_by(
                Experiment.created_at.desc(), Experiment.sequence.desc())
        .limit(min(max(limit, 1), 1000)))
    return [ExperimentListItem(**ExperimentOut.model_validate(e).model_dump(),
                               investigation_name=name) for e, name in rows]


def _completed(db: Session, user: User, investigation_id: str) -> Investigation:
    i = owned(db, user, Investigation, investigation_id, "investigation")
    if i.status != "completed":
        raise HTTPException(409, "the investigation has not finished")
    return i


@router.get("/investigations/{investigation_id}/repairs", tags=["repairs"])
def list_repairs(investigation_id: str, db: Db, user: CurrentUser) -> list[RepairOut]:
    """Attempt 0 is the ranking of candidates. Later attempts are independent verifications."""
    owned(db, user, Investigation, investigation_id, "investigation")
    return [RepairOut.model_validate(r) for r in db.scalars(select(Repair).where(
        Repair.investigation_id == investigation_id).order_by(Repair.attempt))]


@router.post("/investigations/{investigation_id}/repairs/rank", status_code=201,
             tags=["repairs"])
def rank(investigation_id: str, request: Request, db: Db, user: CurrentUser, cfg: Config
         ) -> RepairOut:
    """Estimate every repair by cross-fitting on investigation data."""
    i = _completed(db, user, investigation_id)
    r = db.scalar(select(Repair).where(Repair.investigation_id == i.id, Repair.attempt == 0))
    if r is not None and r.status in ("processing", "ready"):
        return RepairOut.model_validate(r)
    check_job_quota(db, user, cfg)
    r = r or Repair(investigation_id=i.id, attempt=0, name="ranking")
    r.status, r.error = "processing", None
    db.add(r)
    db.flush()
    enqueue(db, project_id=i.project_id, user_id=user.id, kind="rank_repairs", subject_id=r.id)
    audit(db, request, user, "repair.ranked", i.id)
    db.commit()
    return RepairOut.model_validate(r)


@router.post("/investigations/{investigation_id}/repairs", status_code=201, tags=["repairs"])
def verify(investigation_id: str, body: RepairIn, request: Request, db: Db, user: CurrentUser,
           cfg: Config) -> RepairOut:
    """Judge one repair on data no earlier step has seen.

    Every verification on the same rows makes a false acceptance more likely, so the k-th is
    tested at level 0.05 / (k (k + 1)). All verifications on this deployment file count, in every
    investigation of yours. The levels sum to 0.05 however many repairs are tried.
    """
    i = _completed(db, user, investigation_id)
    if body.repair not in REPAIRS:
        raise HTTPException(422, f"unknown repair; choose from {sorted(REPAIRS)}")
    done = db.scalar(select(Repair).where(Repair.investigation_id == i.id,
                                          Repair.name == body.repair,
                                          Repair.status.in_(("processing", "ready"))))
    if done is not None:
        return RepairOut.model_validate(done)
    check_job_quota(db, user, cfg)
    latest = db.scalar(select(func.max(Repair.attempt)).where(
        Repair.investigation_id == i.id)) or 0
    r = Repair(investigation_id=i.id, attempt=latest + 1, trial=next_trial(db, i),
               name=body.repair)
    db.add(r)
    db.flush()
    enqueue(db, project_id=i.project_id, user_id=user.id, kind="verify_repair", subject_id=r.id)
    audit(db, request, user, "repair.verified", i.id, repair=body.repair, attempt=r.attempt)
    db.commit()
    return RepairOut.model_validate(r)


@router.post("/repairs/{repair_id}/adopt", status_code=201, tags=["repairs"])
def adopt(repair_id: str, request: Request, db: Db, user: CurrentUser) -> ModelOut:
    """Register an accepted repair as a new version of the model."""
    r = db.get(Repair, repair_id)
    if r is None:
        raise HTTPException(404, "repair not found")
    i = owned(db, user, Investigation, r.investigation_id, "repair")
    if r.status != "ready" or r.result is None or r.result.get("decision") != "accept":
        raise HTTPException(409, "only a repair the verifier accepted can be adopted")
    if r.model_id:
        existing = db.get(Model, r.model_id)
        if existing:
            return ModelOut.model_validate(existing)
    base = owned(db, user, Model, i.model_id, "model")
    conclusion: dict[str, Any] = i.conclusion or {}
    m = Model(project_id=i.project_id, name=base.name, kind="repaired",
              version=next_version(db, Model, i.project_id, base.name),
              training_dataset_id=base.training_dataset_id, status="ready",
              metrics={**r.result["after"], "source": "repair verification data"},
              spec={"base": base.spec, "base_model_id": base.id, "repair": r.name,
                    "repair_id": r.id, "investigation_id": i.id, "slice": chosen_slice(i),
                    "deployment_dataset_id": i.deployment_dataset_id,
                    "suspect_feature": conclusion["suspect_feature"],
                    "acquired": acquired_blob(db, i.id)})
    db.add(m)
    db.flush()
    r.model_id = m.id
    audit(db, request, user, "repair.adopted", m.id, repair=r.name, investigation=i.id)
    db.commit()
    return ModelOut.model_validate(m)


@router.get("/investigations/{investigation_id}/report", tags=["investigations"])
def report(investigation_id: str, db: Db, user: CurrentUser, format: str = "markdown"
           ) -> Response:
    """Export a finished investigation as ``markdown`` or ``json``."""
    i = _completed(db, user, investigation_id)
    detail = get_investigation(investigation_id, db, user)
    name = f"empirica-{i.id[:8]}"
    if format == "json":
        payload = detail.model_dump_json(indent=2)
        return Response(payload, media_type="application/json", headers={
            "content-disposition": f'attachment; filename="{name}.json"'})
    if format != "markdown":
        raise HTTPException(422, "format must be markdown or json")
    model = db.get(Model, i.model_id)
    training = db.get(Dataset, model.training_dataset_id) if model else None
    repairs = list(db.scalars(select(Repair).where(Repair.investigation_id == i.id)
                              .order_by(Repair.attempt)))
    text = markdown_report(detail, model, training, db.get(Dataset, i.deployment_dataset_id),
                           repairs)
    return Response(text, media_type="text/markdown; charset=utf-8", headers={
        "content-disposition": f'attachment; filename="{name}.md"'})
