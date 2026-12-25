"""Request-scoped dependencies: database, identity, ownership and audit."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import timedelta
from typing import Annotated, Any, TypeVar

from fastapi import Depends, HTTPException, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from empirica_server.db import (
    ApiKey,
    AuditEvent,
    Base,
    Dataset,
    Investigation,
    LoginSession,
    Measurement,
    Project,
    User,
    now,
)
from empirica_server.jobs import active_jobs
from empirica_server.security import KEY_PREFIX, token_digest
from empirica_server.settings import Settings
from empirica_server.storage import BlobStore

COOKIE = "empirica_session"
CSRF_HEADER = "x-requested-with"
log = logging.getLogger("empirica.audit")


def database(request: Request) -> Iterator[Session]:
    yield from request.app.state.db.scope()


def settings(request: Request) -> Settings:
    value: Settings = request.app.state.settings
    return value


def blobs(request: Request) -> BlobStore:
    value: BlobStore = request.app.state.store
    return value


Db = Annotated[Session, Depends(database)]
Config = Annotated[Settings, Depends(settings)]
Store = Annotated[BlobStore, Depends(blobs)]


def current_user(request: Request, db: Db) -> User:
    """Authenticate by API key or session cookie.

    Cookie requests that change state must also carry a custom header. Browsers do not let other
    sites add one without CORS permission, which this service never grants, so forged
    cross-site requests fail even if SameSite cookies are not honoured.
    """
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        token = header[7:].strip()
        key = db.scalar(select(ApiKey).where(ApiKey.key_hash == token_digest(token))) \
            if token.startswith(KEY_PREFIX) else None
        if key is None or key.revoked_at is not None:
            raise HTTPException(401, "invalid API key")
        if key.last_used_at is None or now() - key.last_used_at > timedelta(minutes=1):
            key.last_used_at = now()
            db.commit()
        user = db.get(User, key.user_id)
    else:
        cookie = request.cookies.get(COOKIE)
        session = db.scalar(select(LoginSession).where(
            LoginSession.token_hash == token_digest(cookie))) if cookie else None
        if session is None or session.expires_at <= now():
            raise HTTPException(401, "sign in required")
        if request.method not in ("GET", "HEAD") and not request.headers.get(CSRF_HEADER):
            raise HTTPException(403, f"missing {CSRF_HEADER} header")
        user = db.get(User, session.user_id)
    if user is None or not user.is_active:
        raise HTTPException(401, "account is not active")
    return user


CurrentUser = Annotated[User, Depends(current_user)]
Row = TypeVar("Row", bound=Base)


def owned_project(db: Session, user: User, project_id: str) -> Project:
    project = db.get(Project, project_id)
    # The same answer for "missing" and "someone else's", so ids cannot be probed.
    if project is None or project.owner_id != user.id:
        raise HTTPException(404, "project not found")
    return project


def owned(db: Session, user: User, kind: type[Row], key: str, label: str) -> Row:
    """Fetch a row that belongs to one of the user's projects."""
    row: Any = db.get(kind, key)
    if row is not None:
        project = db.get(Project, row.project_id)
        if project is not None and project.owner_id == user.id:
            found: Row = row
            return found
    raise HTTPException(404, f"{label} not found")


def audit(db: Session, request: Request, user: User | None, action: str, subject: str,
          **detail: Any) -> None:
    address = request.client.host if request.client else None
    db.add(AuditEvent(user_id=user.id if user else None, action=action, subject=subject,
                      detail=detail, address=address))
    log.info(action, extra={"user_id": user.id if user else None, "subject": subject,
                            "request_id": request.state.request_id})


def check_job_quota(db: Session, user: User, cfg: Settings) -> None:
    if active_jobs(db, user.id) >= cfg.max_active_jobs_per_user:
        raise HTTPException(429, f"limit of {cfg.max_active_jobs_per_user} active jobs reached; "
                                 "wait for one to finish")


def check_storage_quota(db: Session, user: User, cfg: Settings) -> int:
    used = db.scalar(select(func.coalesce(func.sum(Dataset.size_bytes), 0)).join(
        Project, Project.id == Dataset.project_id).where(Project.owner_id == user.id)) or 0
    answers = db.scalar(select(func.coalesce(func.sum(Measurement.answer_bytes), 0)).join(
        Investigation, Investigation.id == Measurement.investigation_id).join(
            Project, Project.id == Investigation.project_id).where(
                Project.owner_id == user.id)) or 0
    left = cfg.max_storage_mb_per_user * (1 << 20) - int(used) - int(answers)
    if left <= 0:
        raise HTTPException(413, "storage quota is used up; delete datasets to continue")
    return left
