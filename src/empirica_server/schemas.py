"""Request and response contracts. The OpenAPI document is generated from these."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, StringConstraints

# No control characters: databases reject some, and none belong in a label.
PRINTABLE = r"^[^\x00-\x1f\x7f]*$"
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120,
                                         pattern=PRINTABLE)]
Column = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128,
                                           pattern=PRINTABLE)]
Status = Literal["processing", "ready", "failed", "cancelled"]


class Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Credentials(In):
    email: EmailStr
    password: str = Field(min_length=1, max_length=200)


class Registration(In):
    email: EmailStr
    password: str = Field(min_length=12, max_length=200)


class UserOut(Out):
    id: str
    email: str
    created_at: datetime


class ApiKeyIn(In):
    name: Name


class ApiKeyOut(Out):
    id: str
    name: str
    prefix: str
    created_at: datetime
    last_used_at: datetime | None
    revoked_at: datetime | None


class ApiKeyCreated(ApiKeyOut):
    token: str = Field(description="Shown once. Only a digest is stored.")


class ProjectIn(In):
    name: Name
    description: str = Field("", max_length=2000, pattern=r"^[^\x00]*$")


class ProjectOut(Out):
    id: str
    name: str
    description: str
    created_at: datetime


class ProjectSummary(ProjectOut):
    datasets: int
    models: int
    investigations: int
    open_measurements: int
    open_alerts: int


class DatasetOut(Out):
    id: str
    project_id: str
    name: str
    version: int
    kind: Literal["tabular", "timeseries"]
    target: str | None
    size_bytes: int
    status: Status
    error: str | None
    n_rows: int | None
    n_columns: int | None
    blob: str = Field(description="SHA-256 of the file: the dataset's identity.")
    created_at: datetime


class DatasetDetail(DatasetOut):
    profile: dict[str, Any] | None


class RecipeIn(In):
    kind: Literal["recipe"]
    name: Name
    training_dataset_id: str
    target: Column
    positive: str | None = Field(None, max_length=200)
    features: list[Column] | None = Field(None, max_length=200)
    learner: dict[str, Any] = Field(description="Model family and settings; see /capabilities.")


class PredictionsIn(In):
    kind: Literal["predictions"]
    name: Name
    target: Column
    positive: str | None = Field(None, max_length=200)
    probability_column: Column


class ForecasterIn(In):
    family: Literal["seasonal_naive", "ridge_lags", "boosted_lags"] = "ridge_lags"
    horizon: int = Field(7, ge=1, le=365)
    season: int = Field(7, ge=1, le=366)
    folds: int = Field(6, ge=2, le=50)


class ForecastIn(In):
    kind: Literal["forecast"]
    name: Name
    training_dataset_id: str
    time_column: Column
    value_column: Column
    forecaster: ForecasterIn = ForecasterIn()


ModelIn = Annotated[RecipeIn | PredictionsIn | ForecastIn, Field(discriminator="kind")]


class ModelOut(Out):
    id: str
    project_id: str
    name: str
    version: int
    kind: Literal["recipe", "predictions", "forecast", "repaired"]
    spec: dict[str, Any]
    training_dataset_id: str | None
    status: Status
    error: str | None
    created_at: datetime
    error_rate: float | None = None
    auc: float | None = None


class ModelDetail(ModelOut):
    metrics: dict[str, Any] | None
    capabilities: list[str]


class EvaluationIn(In):
    dataset_id: str


class EvaluationOut(Out):
    id: str
    model_id: str
    dataset_id: str
    dataset_name: str = ""
    status: Status
    error: str | None
    result: dict[str, Any] | None
    created_at: datetime


InvestigationStatus = Literal[
    "discovering", "slices_ready", "no_failure_found", "queued", "running",
    "awaiting_measurement", "completed", "failed", "cancelled"]
PurchasedExperiment = Literal["audit_labels", "remeasure", "acquire_train"]


class InvestigationIn(In):
    name: Name
    model_id: str
    deployment_dataset_id: str


class StartIn(In):
    slice_index: int = Field(0, ge=0, le=20)
    budget: float = Field(20.0, ge=1, le=100)
    unavailable: list[PurchasedExperiment] = Field(
        default_factory=list, description="Measurements that nobody can supply for this case.")
    use_history: bool = Field(
        False, description="Weight causes by how often this project has confirmed them before.")
    seed: int = Field(0, ge=0, le=1_000_000)


class InvestigationOut(Out):
    id: str
    project_id: str
    name: str
    model_id: str
    deployment_dataset_id: str
    status: InvestigationStatus
    error: str | None
    created_at: datetime
    finished_at: datetime | None
    slice_index: int | None
    config: dict[str, Any]
    verdict: str | None = None
    leading: str | None = None
    slice_description: str | None = None


class MeasurementOut(Out):
    id: str
    investigation_id: str
    experiment: str
    status: Literal["open", "submitted", "declined"]
    count: int
    created_at: datetime
    answered_at: datetime | None
    demo_available: bool = False


class ExperimentOut(Out):
    id: str
    investigation_id: str
    sequence: int
    name: str
    status: str
    record: dict[str, Any]
    previous_hash: str
    entry_hash: str
    seconds: float
    created_at: datetime


class ExperimentListItem(ExperimentOut):
    investigation_name: str


class JobOut(Out):
    id: str
    project_id: str
    kind: str
    subject_id: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    attempts: int
    progress: dict[str, Any] | None
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    cpu_seconds: float | None
    peak_memory_mb: float | None


class InvestigationDetail(InvestigationOut):
    discovery: dict[str, Any] | None
    conclusion: dict[str, Any] | None
    experiments: list[ExperimentOut]
    measurements: list[MeasurementOut]
    job: JobOut | None = Field(description="Latest job, for live status.")
    ledger_intact: bool | None
    next_trial: int = Field(description="Trial number the next repair verification would get. The "
                                        "k-th trial is tested at level 0.05 / (k (k + 1)).")


class RepairIn(In):
    repair: str = Field(max_length=40)


class RepairOut(Out):
    id: str
    investigation_id: str
    attempt: int
    trial: int = Field(description="Place among all verifications on the same rows.")
    name: str
    status: Status
    error: str | None
    result: dict[str, Any] | None
    model_id: str | None
    created_at: datetime


class MonitorSettings(In):
    psi_threshold: float = Field(0.20, gt=0, le=10)
    false_discovery_rate: float = Field(0.01, gt=0, le=0.5)
    error_increase: float = Field(0.03, ge=0, le=1)
    alpha: float = Field(0.01, gt=0, le=0.5)
    missing_increase: float = Field(0.05, gt=0, le=1)


class MonitorIn(In):
    name: Name
    model_id: str
    reference_dataset_id: str
    config: MonitorSettings = MonitorSettings()


class MonitorOut(Out):
    id: str
    project_id: str
    name: str
    model_id: str
    reference_dataset_id: str
    config: dict[str, Any]
    created_at: datetime


class BatchIn(In):
    dataset_id: str
    observed_at: datetime | None = None


class BatchOut(Out):
    id: str
    monitor_id: str
    dataset_id: str
    dataset_name: str = ""
    observed_at: datetime
    status: Status
    error: str | None
    result: dict[str, Any] | None


class AlertOut(Out):
    id: str
    project_id: str
    monitor_id: str
    batch_id: str
    kind: str
    severity: Literal["warning", "critical"]
    message: str
    created_at: datetime
    acknowledged_at: datetime | None


class MonitorDetail(MonitorOut):
    batches: list[BatchOut]
    alerts: list[AlertOut]


class AuditOut(Out):
    id: str
    action: str
    subject: str
    detail: dict[str, Any]
    created_at: datetime


class Capability(BaseModel):
    modality: str
    support: Literal["full", "partial", "predictions_only"]
    discover: bool
    diagnose: bool
    repair: bool
    monitor: bool
    note: str


class Capabilities(BaseModel):
    version: str
    model_families: dict[str, bool]
    family_defaults: dict[str, dict[str, Any]]
    modalities: list[Capability]
    experiments: list[dict[str, Any]]
    hypotheses: list[dict[str, Any]]
    repairs: list[dict[str, str]]
    limits: dict[str, float]


class DemoOut(BaseModel):
    project: ProjectOut


class Problem(BaseModel):
    """Every error response has this shape."""

    detail: str
    request_id: str
