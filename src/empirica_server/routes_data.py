"""Projects, datasets, models, evaluations and jobs."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from sqlalchemy import func, or_, select

from empirica.learner import learner_from_dict
from empirica_server import demo
from empirica_server.db import (
    Alert,
    Dataset,
    Evaluation,
    Investigation,
    Job,
    Measurement,
    Model,
    Monitor,
    MonitorBatch,
    Project,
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
from empirica_server.jobs import enqueue
from empirica_server.schemas import (
    DatasetDetail,
    DatasetOut,
    DemoOut,
    EvaluationIn,
    EvaluationOut,
    JobOut,
    ModelDetail,
    ModelIn,
    ModelOut,
    Name,
    ProjectIn,
    ProjectOut,
    ProjectSummary,
    RecipeIn,
)
from empirica_server.storage import TooLarge

router = APIRouter()
CAPABILITIES = {"recipe": ["evaluate", "discover", "diagnose", "repair", "monitor"],
                "repaired": ["evaluate", "monitor"],
                "predictions": ["evaluate", "discover", "monitor"], "forecast": ["backtest"]}


@router.get("/projects", tags=["projects"])
def list_projects(db: Db, user: CurrentUser) -> list[ProjectSummary]:
    out = []
    for p in db.scalars(select(Project).where(Project.owner_id == user.id)
                        .order_by(Project.created_at.desc())):
        def count(kind: type[Any], *where: Any, project: Project = p) -> int:
            return db.scalar(select(func.count()).select_from(kind).where(
                kind.project_id == project.id, *where)) or 0
        waiting = db.scalar(select(func.count()).select_from(Measurement).join(
            Investigation, Investigation.id == Measurement.investigation_id).where(
                Investigation.project_id == p.id, Measurement.status == "open")) or 0
        out.append(ProjectSummary(
            **ProjectOut.model_validate(p).model_dump(), datasets=count(Dataset),
            models=count(Model), investigations=count(Investigation), open_measurements=waiting,
            open_alerts=count(Alert, Alert.acknowledged_at.is_(None))))
    return out


@router.post("/projects", status_code=201, tags=["projects"])
def create_project(body: ProjectIn, request: Request, db: Db, user: CurrentUser) -> ProjectOut:
    project = Project(owner_id=user.id, name=body.name, description=body.description)
    db.add(project)
    db.flush()
    audit(db, request, user, "project.created", project.id, name=body.name)
    db.commit()
    return ProjectOut.model_validate(project)


@router.post("/demo", status_code=201, tags=["projects"])
def create_demo(request: Request, db: Db, user: CurrentUser, store: Store, cfg: Config
                ) -> DemoOut:
    """Create a project with synthetic data containing one hidden, known fault."""
    check_storage_quota(db, user, cfg)
    check_job_quota(db, user, cfg)
    project = demo.create(db, store, user)
    audit(db, request, user, "project.demo_created", project.id)
    db.commit()
    return DemoOut(project=ProjectOut.model_validate(project))


@router.get("/projects/{project_id}", tags=["projects"])
def get_project(project_id: str, db: Db, user: CurrentUser) -> ProjectOut:
    return ProjectOut.model_validate(owned_project(db, user, project_id))


@router.delete("/projects/{project_id}", status_code=204, tags=["projects"])
def delete_project(project_id: str, request: Request, db: Db, user: CurrentUser) -> None:
    """Delete a project and everything in it."""
    project = owned_project(db, user, project_id)
    db.delete(project)
    audit(db, request, user, "project.deleted", project_id, name=project.name)
    db.commit()


def next_version(db: Db, kind: type[Dataset] | type[Model], project_id: str, name: str) -> int:
    latest = db.scalar(select(func.max(kind.version)).where(
        kind.project_id == project_id, kind.name == name))
    return (latest or 0) + 1


@router.get("/projects/{project_id}/datasets", tags=["datasets"])
def list_datasets(project_id: str, db: Db, user: CurrentUser) -> list[DatasetOut]:
    owned_project(db, user, project_id)
    rows = db.scalars(select(Dataset).where(Dataset.project_id == project_id)
                      .order_by(Dataset.created_at.desc()))
    return [DatasetOut.model_validate(r) for r in rows]


@router.post("/projects/{project_id}/datasets", status_code=201, tags=["datasets"])
def upload_dataset(project_id: str, request: Request, db: Db, user: CurrentUser, cfg: Config,
                   store: Store, name: Annotated[Name, Form()], file: Annotated[UploadFile, File()],
                   kind: Annotated[str, Form(pattern="^(tabular|timeseries)$")] = "tabular",
                   target: Annotated[str | None, Form(max_length=128)] = None,
                   time_column: Annotated[str | None, Form(max_length=128)] = None,
                   value_column: Annotated[str | None, Form(max_length=128)] = None
                   ) -> DatasetOut:
    """Upload a CSV file. A repeated name creates a new version; versions are immutable.

    The file is stored without being parsed here. A sandboxed job validates and profiles it.
    """
    owned_project(db, user, project_id)
    check_job_quota(db, user, cfg)
    left = check_storage_quota(db, user, cfg)
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(415, "only .csv files are accepted")
    if kind == "timeseries" and not (time_column and value_column):
        raise HTTPException(422, "time series need time_column and value_column")
    if any(b"\0" in chunk for chunk in iter(lambda: file.file.read(1 << 20), b"")):
        raise HTTPException(415, "the file is binary, not CSV text")
    file.file.seek(0)
    try:
        blob, size = store.put(file.file, min(cfg.max_upload_mb << 20, left))
    except TooLarge as exc:
        raise HTTPException(413, f"file is {exc}") from exc
    d = Dataset(project_id=project_id, name=name, kind=kind, target=target or None, blob=blob,
                version=next_version(db, Dataset, project_id, name), size_bytes=size)
    db.add(d)
    db.flush()
    enqueue(db, project_id=project_id, user_id=user.id, kind="profile_dataset", subject_id=d.id,
            params={"time_column": time_column, "value_column": value_column})
    audit(db, request, user, "dataset.uploaded", d.id, name=name, version=d.version, sha256=blob)
    db.commit()
    return DatasetOut.model_validate(d)


@router.get("/datasets/{dataset_id}", tags=["datasets"])
def get_dataset(dataset_id: str, db: Db, user: CurrentUser) -> DatasetDetail:
    return DatasetDetail.model_validate(owned(db, user, Dataset, dataset_id, "dataset"))


@router.delete("/datasets/{dataset_id}", status_code=204, tags=["datasets"])
def delete_dataset(dataset_id: str, request: Request, db: Db, user: CurrentUser) -> None:
    """Delete a dataset that nothing depends on. Provenance would break otherwise."""
    d = owned(db, user, Dataset, dataset_id, "dataset")
    used = (db.scalar(select(Model.id).where(Model.training_dataset_id == d.id).limit(1))
            or db.scalar(select(Investigation.id).where(
                Investigation.deployment_dataset_id == d.id).limit(1))
            or db.scalar(select(Evaluation.id).where(Evaluation.dataset_id == d.id).limit(1))
            or db.scalar(select(Monitor.id).where(Monitor.reference_dataset_id == d.id).limit(1))
            or db.scalar(select(MonitorBatch.id).where(
                MonitorBatch.dataset_id == d.id).limit(1)))
    if used:
        raise HTTPException(409, "this dataset is used by a model, investigation or monitor")
    db.delete(d)
    audit(db, request, user, "dataset.deleted", dataset_id, name=d.name)
    db.commit()


def ready_dataset(db: Db, user: CurrentUser, dataset_id: str, project_id: str,
                  kind: str = "tabular") -> Dataset:
    d = owned(db, user, Dataset, dataset_id, "dataset")
    if d.project_id != project_id:
        raise HTTPException(422, "the dataset belongs to another project")
    if d.kind != kind:
        raise HTTPException(422, f"a {kind} dataset is needed")
    if d.status != "ready":
        raise HTTPException(409, "the dataset has not finished processing"
                            if d.status == "processing" else "the dataset failed validation")
    return d


def model_out(m: Model) -> ModelOut:
    out = ModelOut.model_validate(m)
    metrics = m.metrics or {}
    out.error_rate, out.auc = metrics.get("error_rate"), metrics.get("auc")
    return out


@router.get("/projects/{project_id}/models", tags=["models"])
def list_models(project_id: str, db: Db, user: CurrentUser) -> list[ModelOut]:
    owned_project(db, user, project_id)
    return [model_out(m) for m in db.scalars(select(Model).where(
        Model.project_id == project_id).order_by(Model.created_at.desc()))]


@router.post("/projects/{project_id}/models", status_code=201, tags=["models"])
def register_model(project_id: str, body: ModelIn, request: Request, db: Db, user: CurrentUser,
                   cfg: Config) -> ModelOut:
    """Register a model.

    * ``recipe``: a model family with settings, trained here. Supports the full investigation.
    * ``predictions``: scores made elsewhere, as a column in your datasets. Any model, any
      modality; supports discovery and monitoring but not causal experiments, which need
      retraining.
    * ``forecast``: a time-series forecaster, backtested on its dataset.

    Model files are never accepted, because loading them can execute code.
    """
    owned_project(db, user, project_id)
    spec: dict[str, Any]
    training: Dataset | None = None
    if isinstance(body, RecipeIn):
        training = ready_dataset(db, user, body.training_dataset_id, project_id)
        try:
            learner = learner_from_dict(body.learner)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        spec = {"learner": learner.to_dict(), "target": body.target, "positive": body.positive,
                "features": body.features}
    elif body.kind == "predictions":
        spec = {"target": body.target, "positive": body.positive,
                "probability_column": body.probability_column}
    else:
        training = ready_dataset(db, user, body.training_dataset_id, project_id, "timeseries")
        spec = {"time_column": body.time_column, "value_column": body.value_column,
                "forecaster": body.forecaster.model_dump()}
    m = Model(project_id=project_id, name=body.name, kind=body.kind, spec=spec,
              version=next_version(db, Model, project_id, body.name),
              training_dataset_id=training.id if training else None,
              status="processing" if training else "ready")
    db.add(m)
    db.flush()
    if training:
        check_job_quota(db, user, cfg)
        enqueue(db, project_id=project_id, user_id=user.id, kind="train_model", subject_id=m.id)
    audit(db, request, user, "model.registered", m.id, name=body.name, kind=body.kind)
    db.commit()
    return model_out(m)


@router.get("/models/{model_id}", tags=["models"])
def get_model(model_id: str, db: Db, user: CurrentUser) -> ModelDetail:
    m = owned(db, user, Model, model_id, "model")
    return ModelDetail(**model_out(m).model_dump(), metrics=m.metrics,
                       capabilities=CAPABILITIES[m.kind])


def evaluation_out(db: Db, e: Evaluation) -> EvaluationOut:
    out = EvaluationOut.model_validate(e)
    d = db.get(Dataset, e.dataset_id)
    out.dataset_name = f"{d.name} v{d.version}" if d else "deleted dataset"
    return out


@router.get("/models/{model_id}/evaluations", tags=["models"])
def list_evaluations(model_id: str, db: Db, user: CurrentUser) -> list[EvaluationOut]:
    owned(db, user, Model, model_id, "model")
    return [evaluation_out(db, e) for e in db.scalars(select(Evaluation).where(
        Evaluation.model_id == model_id).order_by(Evaluation.created_at.desc()))]


@router.post("/models/{model_id}/evaluations", status_code=201, tags=["models"])
def evaluate(model_id: str, body: EvaluationIn, request: Request, db: Db, user: CurrentUser,
             cfg: Config) -> EvaluationOut:
    """Score a model on a labelled dataset."""
    m = owned(db, user, Model, model_id, "model")
    if m.kind == "forecast":
        raise HTTPException(422, "forecasters are evaluated by backtest when registered")
    if m.status != "ready":
        raise HTTPException(409, "the model is not ready")
    d = ready_dataset(db, user, body.dataset_id, m.project_id)
    existing = db.scalar(select(Evaluation).where(
        Evaluation.model_id == m.id, Evaluation.dataset_id == d.id))
    if existing and existing.status in ("processing", "ready"):
        return evaluation_out(db, existing)
    check_job_quota(db, user, cfg)
    e = existing or Evaluation(model_id=m.id, dataset_id=d.id)
    e.status, e.error = "processing", None
    db.add(e)
    db.flush()
    enqueue(db, project_id=m.project_id, user_id=user.id, kind="evaluate_model", subject_id=e.id)
    audit(db, request, user, "model.evaluated", m.id, dataset=d.id)
    db.commit()
    return evaluation_out(db, e)


@router.get("/projects/{project_id}/jobs", tags=["jobs"])
def list_jobs(project_id: str, db: Db, user: CurrentUser, active: bool = False,
              limit: int = 50) -> list[JobOut]:
    owned_project(db, user, project_id)
    query = select(Job).where(Job.project_id == project_id)
    if active:
        query = query.where(or_(Job.status == "queued", Job.status == "running"))
    return [JobOut.model_validate(j) for j in db.scalars(
        query.order_by(Job.created_at.desc()).limit(min(max(limit, 1), 200)))]


@router.post("/jobs/{job_id}/cancel", tags=["jobs"])
def cancel_job(job_id: str, request: Request, db: Db, user: CurrentUser) -> JobOut:
    """Stop a job. A running one is killed at its next heartbeat, within seconds."""
    job = owned(db, user, Job, job_id, "job")
    if job.status not in ("queued", "running"):
        raise HTTPException(409, f"the job has already {job.status}")
    job.cancel_requested = True
    audit(db, request, user, "job.cancelled", job.id, kind=job.kind)
    db.commit()
    return JobOut.model_validate(job)
