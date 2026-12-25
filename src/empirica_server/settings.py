"""Configuration from environment variables prefixed with ``EMPIRICA_``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EMPIRICA_", env_file=".env", extra="ignore")

    environment: str = Field("development", pattern="^(development|production|test)$")
    database_url: str = "sqlite:///./artifacts/empirica.db"

    storage: str = Field("local", pattern="^(local|s3)$")
    storage_path: Path = Path("artifacts/blobs")
    s3_bucket: str = ""
    s3_endpoint: str | None = None

    allow_signup: bool = True
    session_hours: int = 24 * 7
    secure_cookies: bool = False
    login_attempts: int = 10
    login_window_minutes: int = 15
    # Addresses whose X-Forwarded-For header is believed; "*" only if nothing else can connect.
    trusted_proxies: str = "127.0.0.1"
    metrics_token: str = ""

    max_upload_mb: int = 50
    max_rows: int = 200_000
    max_columns: int = 200
    max_storage_mb_per_user: int = 1024
    max_active_jobs_per_user: int = 4

    job_timeout_seconds: int = 3600
    job_memory_mb: int = 4096  # shared by all processes of one job
    job_max_attempts: int = 2
    job_lease_seconds: int = 60
    engine_workers: int = 1
    engine_twins: int = 16  # simulated worlds kept per cause
    engine_candidates: int = 64  # simulated worlds drawn per cause
    worker_poll_seconds: float = 1.0

    @model_validator(mode="after")
    def _safe_production(self) -> Settings:
        """Refuse to start in production with development defaults."""
        if self.environment == "production":
            problems = []
            if self.database_url.startswith("sqlite"):
                problems.append("EMPIRICA_DATABASE_URL must point to PostgreSQL")
            if not self.secure_cookies:
                problems.append("EMPIRICA_SECURE_COOKIES must be true")
            if not self.metrics_token:
                problems.append("EMPIRICA_METRICS_TOKEN must be set")
            if problems:
                raise ValueError("unsafe production configuration: " + "; ".join(problems))
        if self.storage == "s3" and not self.s3_bucket:
            raise ValueError("EMPIRICA_S3_BUCKET is required when EMPIRICA_STORAGE=s3")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
