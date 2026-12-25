"""What each background job reads, runs and writes back."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from empirica.hypotheses import MODELLED
from empirica.ledger import GENESIS, digest
from empirica_server.db import (
    Alert,
    Base,
    Dataset,
    Evaluation,
    Experiment,
    Investigation,
    Job,
    Measurement,
    Model,
    Monitor,
    MonitorBatch,
    Project,
    Repair,
    now,
)
from empirica_server.sandbox import Outcome
from empirica_server.settings import Settings
from empirica_server.storage import BlobStore

T = TypeVar("T", bound=Base)
ENGINE_KINDS = ("recipe", "repaired")


@dataclass
class Plan:
    """Inputs for one task."""

    task: str
    params: dict[str, Any]
    files: dict[str, str] = field(default_factory=dict)  # file name -> blob key


@dataclass(frozen=True)
class Context:
    db: Session
    store: BlobStore
    settings: Settings


def get(db: Session, kind: type[T], key: str | None) -> T:
    row = db.get(kind, key) if key else None
    if row is None:
        raise LookupError(f"{kind.__name__} no longer exists")
    return row


def model_files(ctx: Context, model: Model) -> dict[str, str]:
    """Blobs needed to rebuild a model."""
    files: dict[str, str] = {}
    if model.training_dataset_id:
        files["training.csv"] = get(ctx.db, Dataset, model.training_dataset_id).blob
    if model.kind == "repaired":
        files["deployment.csv"] = get(ctx.db, Dataset, model.spec["deployment_dataset_id"]).blob
        if model.spec.get("acquired"):
            files["answer_acquire_train.csv"] = model.spec["acquired"]
    return files


def _dataset(ctx: Context, job: Job) -> Plan:
    d = get(ctx.db, Dataset, job.subject_id)
    return Plan("profile_dataset", {"kind": d.kind, "target": d.target, **job.params},
                {"data.csv": d.blob})


def _dataset_done(ctx: Context, job: Job, r: dict[str, Any], out: Path) -> None:
    d = get(ctx.db, Dataset, job.subject_id)
    d.profile, d.status, d.error = r["profile"], "ready", None
    d.n_rows, d.n_columns = r["profile"]["rows"], len(r["profile"]["columns"])


def _model(ctx: Context, job: Job) -> Plan:
    m = get(ctx.db, Model, job.subject_id)
    return Plan("train_model", {"kind": m.kind, "spec": m.spec},
                {"training.csv": get(ctx.db, Dataset, m.training_dataset_id).blob})


def _model_done(ctx: Context, job: Job, r: dict[str, Any], out: Path) -> None:
    m = get(ctx.db, Model, job.subject_id)
    m.metrics, m.spec, m.status, m.error = r["metrics"], r["spec"], "ready", None


def _evaluation(ctx: Context, job: Job) -> Plan:
    e = get(ctx.db, Evaluation, job.subject_id)
    m = get(ctx.db, Model, e.model_id)
    fitted = {get(ctx.db, Dataset, k).blob for k in (
        m.training_dataset_id, m.spec.get("deployment_dataset_id")) if k}
    seen = m.kind in ENGINE_KINDS and get(ctx.db, Dataset, e.dataset_id).blob in fitted
    return Plan("evaluate_model", {"kind": m.kind, "spec": m.spec, "in_sample": seen},
                {**model_files(ctx, m), "data.csv": get(ctx.db, Dataset, e.dataset_id).blob})


def _evaluation_done(ctx: Context, job: Job, r: dict[str, Any], out: Path) -> None:
    e = get(ctx.db, Evaluation, job.subject_id)
    e.result, e.status, e.error = r["result"], "ready", None


def _investigation(ctx: Context, job: Job) -> tuple[Investigation, Model, dict[str, str]]:
    i = get(ctx.db, Investigation, job.subject_id)
    m = get(ctx.db, Model, i.model_id)
    files = {**model_files(ctx, m),
             "deployment.csv": get(ctx.db, Dataset, i.deployment_dataset_id).blob}
    return i, m, files


def _discover(ctx: Context, job: Job) -> Plan:
    _, m, files = _investigation(ctx, job)
    return Plan("discover", {"kind": m.kind, "spec": m.spec}, files)


def _discover_done(ctx: Context, job: Job, r: dict[str, Any], out: Path) -> None:
    i = get(ctx.db, Investigation, job.subject_id)
    i.discovery = r["discovery"]
    i.status = "slices_ready" if any(f["confirmed"] for f in r["discovery"]["findings"]) \
        else "no_failure_found"
    i.finished_at = now() if i.status == "no_failure_found" else None


def chosen_slice(i: Investigation) -> list[dict[str, Any]]:
    if i.discovery is None or i.slice_index is None:
        raise LookupError("no slice has been chosen")
    conditions: list[dict[str, Any]] = i.discovery["findings"][i.slice_index]["conditions"]
    return conditions


def history_prior(ctx: Context, i: Investigation) -> list[float] | None:
    """Prior weights learned from this project's earlier supported conclusions.

    Each mechanism starts with weight 2, so a handful of past cases nudges the prior and cannot
    dominate it. Interventional evidence is still required to support any cause.
    """
    if not i.config.get("use_history"):
        return None
    past: Iterable[dict[str, Any] | None] = ctx.db.scalars(select(Investigation.conclusion).where(
        Investigation.project_id == i.project_id, Investigation.id != i.id,
        Investigation.status == "completed"))
    counts = {str(m): 2.0 for m in MODELLED}
    for conclusion in past:
        if conclusion and conclusion["supported"]:
            for part in conclusion["leading"].split(" + "):
                counts[part] += 1
    return [counts[str(m)] for m in MODELLED]


def _investigate(ctx: Context, job: Job) -> Plan:
    i, m, files = _investigation(ctx, job)
    answers = list(ctx.db.scalars(select(Measurement).where(
        Measurement.investigation_id == i.id)))
    given = {a.experiment: a.answer for a in answers if a.status == "submitted" and a.answer}
    files |= {f"answer_{name}.csv": blob for name, blob in given.items()}
    if i.checkpoint:
        files["checkpoint.npz"] = i.checkpoint
    i.status, i.error = "running", None
    declined = {a.experiment for a in answers if a.status == "declined"}
    return Plan("investigate", {
        "spec": m.spec, "slice": chosen_slice(i), "answers": sorted(given),
        "seed": i.config.get("seed", 0), "budget": i.config["budget"],
        "unavailable": sorted({*i.config.get("unavailable", []), *declined}),
        "prior": history_prior(ctx, i), "workers": ctx.settings.engine_workers,
        "twins": ctx.settings.engine_twins, "candidates": ctx.settings.engine_candidates}, files)


def _store_file(ctx: Context, path: Path) -> str:
    with path.open("rb") as f:
        return ctx.store.put(f, 1 << 30)[0]


def save_checkpoint(ctx: Context, job: Job, out: Path) -> None:
    """Keep finished simulations, also when the job failed, timed out or was cancelled."""
    saved = out / "checkpoint.npz"
    i = ctx.db.get(Investigation, job.subject_id) if job.kind == "investigate" else None
    if i is not None and saved.exists():
        i.checkpoint = _store_file(ctx, saved)


def _investigate_done(ctx: Context, job: Job, r: dict[str, Any], out: Path) -> None:
    i = get(ctx.db, Investigation, job.subject_id)
    save_checkpoint(ctx, job, out)
    if "measurement" in r:
        need = r["measurement"]
        m = ctx.db.scalar(select(Measurement).where(
            Measurement.investigation_id == i.id, Measurement.experiment == need["experiment"]))
        m = m or Measurement(investigation_id=i.id, experiment=need["experiment"])
        m.rows, m.count, m.status, m.answer = need["rows"], need["count"], "open", None
        m.template = _store_file(ctx, out / need["template"])
        ctx.db.add(m)
        i.status = "awaiting_measurement"
        return
    for old in ctx.db.scalars(select(Experiment).where(Experiment.investigation_id == i.id)):
        ctx.db.delete(old)
    ctx.db.flush()
    head = GENESIS
    for record in r["experiments"]:
        seconds, _ = record.pop("seconds"), record.pop("scaled_outcome")
        entry = digest({"previous": head, "record": record})
        ctx.db.add(Experiment(investigation_id=i.id, sequence=record["sequence"],
                              name=record["experiment"], status=record["status"], record=record,
                              previous_hash=head, entry_hash=entry, seconds=seconds))
        head = entry
    i.conclusion, i.status, i.finished_at, i.error = r["conclusion"], "completed", now(), None


def ledger_intact(db: Session, i: Investigation) -> bool:
    """Recompute the hash chain from what is stored now."""
    head = GENESIS
    for e in db.scalars(select(Experiment).where(Experiment.investigation_id == i.id)
                        .order_by(Experiment.sequence)):
        if e.previous_hash != head or digest({"previous": head, "record": e.record}) \
                != e.entry_hash:
            return False
        head = e.entry_hash
    return i.conclusion is not None and head == i.conclusion["ledger_head"]


def _repair_plan(ctx: Context, job: Job, task: str, extra: dict[str, Any]) -> Plan:
    r = get(ctx.db, Repair, job.subject_id)
    i = get(ctx.db, Investigation, r.investigation_id)
    m = get(ctx.db, Model, i.model_id)
    if i.conclusion is None:
        raise LookupError("the investigation has no conclusion")
    files = {**model_files(ctx, m),
             "deployment.csv": get(ctx.db, Dataset, i.deployment_dataset_id).blob}
    acquired = acquired_blob(ctx.db, i.id)
    if acquired:
        files["answer_acquire_train.csv"] = acquired
    return Plan(task, {"spec": m.spec, "slice": chosen_slice(i),
                       "suspect_feature": i.conclusion["suspect_feature"], **extra}, files)


def acquired_blob(db: Session, investigation_id: str) -> str | None:
    return db.scalar(select(Measurement.answer).where(
        Measurement.investigation_id == investigation_id,
        Measurement.experiment == "acquire_train", Measurement.status == "submitted"))


def _rank(ctx: Context, job: Job) -> Plan:
    r = get(ctx.db, Repair, job.subject_id)
    i = get(ctx.db, Investigation, r.investigation_id)
    relevant = i.conclusion["relevant_repairs"] if i.conclusion else []
    return _repair_plan(ctx, job, "rank_repairs", {"relevant": relevant})


def trial_alpha(trial: int, total: float = 0.05) -> float:
    """Error budget for the k-th repair verified on the same rows. Sums to ``total``."""
    return total / (trial * (trial + 1))


def next_trial(db: Session, i: Investigation) -> int:
    """Count verifications on this deployment file in all of the owner's investigations.

    The split into parts depends only on the file, so a second investigation, another project or
    a re-upload of the same file all reuse the same verification rows.
    """
    owner = select(Project.owner_id).where(Project.id == i.project_id).scalar_subquery()
    blob = select(Dataset.blob).where(Dataset.id == i.deployment_dataset_id).scalar_subquery()
    latest = db.scalar(select(func.max(Repair.trial)).join(
        Investigation, Investigation.id == Repair.investigation_id).join(
            Dataset, Dataset.id == Investigation.deployment_dataset_id).join(
                Project, Project.id == Investigation.project_id).where(
                    Project.owner_id == owner, Dataset.blob == blob))
    return (latest or 0) + 1


def _verify(ctx: Context, job: Job) -> Plan:
    r = get(ctx.db, Repair, job.subject_id)
    return _repair_plan(ctx, job, "verify_repair",
                        {"repair": r.name, "alpha": trial_alpha(r.trial)})


def _repair_done(ctx: Context, job: Job, r: dict[str, Any], out: Path) -> None:
    row = get(ctx.db, Repair, job.subject_id)
    row.result, row.status, row.error = r["result"], "ready", None


def _seen(ctx: Context, m: Model, dataset_id: str) -> bool:
    """Was a repaired model partly fitted on this file?"""
    return m.kind == "repaired" and get(ctx.db, Dataset, dataset_id).blob == get(
        ctx.db, Dataset, m.spec["deployment_dataset_id"]).blob


def _batch(ctx: Context, job: Job) -> Plan:
    b = get(ctx.db, MonitorBatch, job.subject_id)
    monitor = get(ctx.db, Monitor, b.monitor_id)
    m = get(ctx.db, Model, monitor.model_id)
    watched = {}
    for i in ctx.db.scalars(select(Investigation).where(
            Investigation.model_id == m.id, Investigation.slice_index.is_not(None))):
        finding = (i.discovery or {})["findings"][i.slice_index or 0]
        watched[finding["description"]] = finding["conditions"]
    if m.kind == "repaired":
        watched["the repaired slice"] = m.spec["slice"]
    return Plan("monitor_batch", {"kind": m.kind, "spec": m.spec, "config": monitor.config,
                                  "slices": watched if m.kind in ENGINE_KINDS else {},
                                  "held_out_only": _seen(ctx, m, monitor.reference_dataset_id)},
                {**model_files(ctx, m),
                 "reference.csv": get(ctx.db, Dataset, monitor.reference_dataset_id).blob,
                 "data.csv": get(ctx.db, Dataset, b.dataset_id).blob})


def _batch_done(ctx: Context, job: Job, r: dict[str, Any], out: Path) -> None:
    b = get(ctx.db, MonitorBatch, job.subject_id)
    b.result, b.status, b.error = r["result"], "ready", None
    for a in r["result"]["alerts"]:
        ctx.db.add(Alert(project_id=job.project_id, monitor_id=b.monitor_id, batch_id=b.id,
                         kind=a["kind"], severity=a["severity"], message=a["message"]))


Prepare = Callable[[Context, Job], Plan]
Finish = Callable[[Context, Job, dict[str, Any], Path], None]
KINDS: dict[str, tuple[Prepare, Finish, type[Any]]] = {
    "profile_dataset": (_dataset, _dataset_done, Dataset),
    "train_model": (_model, _model_done, Model),
    "evaluate_model": (_evaluation, _evaluation_done, Evaluation),
    "discover": (_discover, _discover_done, Investigation),
    "investigate": (_investigate, _investigate_done, Investigation),
    "rank_repairs": (_rank, _repair_done, Repair),
    "verify_repair": (_verify, _repair_done, Repair),
    "monitor_batch": (_batch, _batch_done, MonitorBatch),
}


def failed(ctx: Context, job: Job, outcome: Outcome) -> None:
    """Record a final failure on whatever the job was about."""
    row = ctx.db.get(KINDS[job.kind][2], job.subject_id)
    if row is None:
        return
    if outcome.error_kind == "measurement" and isinstance(row, Investigation):
        m = ctx.db.scalar(select(Measurement).where(
            Measurement.investigation_id == row.id,
            Measurement.experiment == outcome.detail["experiment"]))
        if m is not None:
            m.status, m.answer, m.answered_at = "open", None, None
        row.status, row.error = "awaiting_measurement", outcome.error
        return
    row.status = "cancelled" if outcome.error_kind == "cancelled" else "failed"
    row.error = outcome.error


def enqueue(db: Session, *, project_id: str, user_id: str, kind: str, subject_id: str,
            params: dict[str, Any] | None = None) -> Job:
    job = Job(project_id=project_id, user_id=user_id, kind=kind, subject_id=subject_id,
              params=params or {})
    db.add(job)
    return job


def active_jobs(db: Session, user_id: str) -> int:
    return db.scalar(select(func.count()).select_from(Job).where(
        Job.user_id == user_id, Job.status.in_(("queued", "running")))) or 0


