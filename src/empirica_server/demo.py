"""A demonstration project: synthetic loan data with one hidden fault, plus a small time series.

The data is generated, not real, and is labelled as synthetic wherever it appears. The correct
answers for measurements are stored separately, so a demo investigation still has to *ask* for a
measurement; the answer is only filled in when the user presses the demo button.
"""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from empirica.benchmark.generator import SCENARIOS, World
from empirica.learner import LearnerConfig
from empirica.types import FloatArray, Slice
from empirica_server.db import Dataset, Investigation, Measurement, Model, Project, User
from empirica_server.jobs import enqueue
from empirica_server.storage import BlobStore

COLUMNS = ("applicant_age", "annual_income_k", "debt_ratio", "months_at_address",
           "credit_utilisation", "recent_inquiries_index", "branch_score", "document_score")
CENTRE = np.array([44.0, 62.0, 0.34, 78.0, 0.45, 50.0, 50.0, 50.0])
SPREAD = np.array([11.0, 18.0, 0.10, 30.0, 0.16, 12.0, 10.0, 10.0])
TARGET = "defaulted"
SEED, SCENARIO = 7, "label_systematic"


def _frame(x: FloatArray, y: Any) -> pd.DataFrame:
    # An increasing rescaling per column: plausible units, same structure.
    out = pd.DataFrame(np.round(CENTRE + SPREAD * x, 4), columns=list(COLUMNS))
    out[TARGET] = np.asarray(y)
    return out


def _put(store: BlobStore, payload: bytes) -> tuple[str, int]:
    return store.put(io.BytesIO(payload), len(payload) + 1)


def _csv(frame: pd.DataFrame) -> bytes:
    return str(frame.to_csv(index=False)).encode()


def create(db: Session, store: BlobStore, user: User) -> Project:
    """Build the project and queue its first jobs."""
    world = World(next(s for s in SCENARIOS if s.name == SCENARIO), SEED)
    rng = np.random.default_rng([SEED, 77])
    train = world.sample(rng, 8000, training=True)
    deploy = world.sample(rng, 12_500, training=False)
    later = world.sample(rng, 1500, training=False)
    drifted = world.sample(rng, 1500, training=False)
    reserve = world.sample(rng, 1500, training=True, only=world.where)
    drifted.x[:, 1] -= 0.9  # incomes fall in the last batch

    project = Project(owner_id=user.id, name="Demo: loan defaults (synthetic)",
                      description="Generated data with one hidden fault. Train on past loans, "
                                  "then find out why the model fails on new ones.")
    db.add(project)
    db.flush()

    answers = {
        "audit_labels": train.y_true.tolist(),
        "remeasure": np.round(CENTRE + SPREAD * deploy.x_true, 4).tolist(),
        "reserve": _frame(reserve.x, reserve.y).to_dict(orient="list")}
    key, _ = _put(store, json.dumps(answers).encode())

    def dataset(name: str, payload: bytes, *, kind: str = "tabular", target: str | None = TARGET,
                params: dict[str, Any] | None = None) -> Dataset:
        blob, size = _put(store, payload)
        d = Dataset(project_id=project.id, name=name, version=1, kind=kind, target=target,
                    blob=blob, size_bytes=size)
        db.add(d)
        db.flush()
        enqueue(db, project_id=project.id, user_id=user.id, kind="profile_dataset",
                subject_id=d.id, params=params)
        return d

    training = dataset("Past loans (training)", _csv(_frame(train.x, train.y)))
    training.demo_answers = key
    dataset("New loans (deployment)", _csv(_frame(deploy.x, deploy.y)))
    dataset("Batch: next month", _csv(_frame(later.x, later.y)))
    dataset("Batch: income shift", _csv(_frame(drifted.x, drifted.y)))
    series = dataset("Daily applications", _csv(_series()), kind="timeseries", target=None,
                     params={"time_column": "date", "value_column": "applications"})

    model = Model(project_id=project.id, name="Default model", version=1, kind="recipe",
                  training_dataset_id=training.id,
                  spec={"learner": LearnerConfig().to_dict(), "target": TARGET, "positive": "1",
                        "features": list(COLUMNS)})
    forecast = Model(project_id=project.id, name="Application forecast", version=1,
                     kind="forecast", training_dataset_id=series.id,
                     spec={"time_column": "date", "value_column": "applications",
                           "forecaster": {"family": "ridge_lags", "horizon": 7, "season": 7,
                                          "folds": 20}})
    db.add_all([model, forecast])
    db.flush()
    for m in (model, forecast):
        enqueue(db, project_id=project.id, user_id=user.id, kind="train_model", subject_id=m.id)
    return project


def _series() -> pd.DataFrame:
    """Weekly pattern plus trend, with a three-week disruption near the end."""
    rng = np.random.default_rng(5)
    n = 420
    t = np.arange(n)
    y = 120 + 0.08 * t + 18 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 5, n)
    y[340:361] += rng.normal(0, 38, 21)
    start = datetime(2025, 1, 1, tzinfo=UTC)
    return pd.DataFrame({"date": [(start + timedelta(days=int(d))).date().isoformat() for d in t],
                         "applications": np.round(y, 1)})


def _source(db: Session, i: Investigation) -> Dataset | None:
    model = db.get(Model, i.model_id)
    training = db.get(Dataset, model.training_dataset_id) if model else None
    deployment = db.get(Dataset, i.deployment_dataset_id)
    # Answers exist only for the deployment file they were generated with.
    if training is None or training.demo_answers is None or deployment is None \
            or deployment.name != "New loans (deployment)" or deployment.version != 1:
        return None
    return training


def answers_available(db: Session, i: Investigation) -> bool:
    return _source(db, i) is not None


def answer(db: Session, store: BlobStore, i: Investigation, m: Measurement,
           conditions: list[dict[str, Any]]) -> str:
    """Build the answer file for one measurement from the stored ground truth."""
    source = _source(db, i)
    if source is None or source.demo_answers is None:
        raise LookupError("no demo answers")
    truth = json.loads(store.read(source.demo_answers))
    if m.experiment == "acquire_train":
        reserve = pd.DataFrame(truth["reserve"])
        inside = Slice.from_list(conditions).mask(reserve[list(COLUMNS)].to_numpy(dtype=float))
        frame = reserve[inside].iloc[:m.count]
        if len(frame) < m.count:
            frame = reserve[inside].sample(m.count, replace=True, random_state=0)
    elif m.experiment == "audit_labels":
        frame = pd.DataFrame({"row_id": [r["row_id"] for r in m.rows],
                              TARGET: [truth["audit_labels"][r["file_row"]] for r in m.rows]})
    else:
        frame = pd.DataFrame([truth["remeasure"][r["file_row"]] for r in m.rows],
                             columns=list(COLUMNS))
        frame.insert(0, "row_id", [r["row_id"] for r in m.rows])
    return _put(store, _csv(frame))[0]
