"""Accounts, sessions, API keys and the audit trail."""

from __future__ import annotations

from datetime import timedelta

from fastapi import APIRouter, HTTPException, Request, Response
from sqlalchemy import delete, select

from empirica_server.db import ApiKey, AuditEvent, LoginSession, User, now
from empirica_server.deps import COOKIE, Config, CurrentUser, Db, audit
from empirica_server.schemas import (
    ApiKeyCreated,
    ApiKeyIn,
    ApiKeyOut,
    AuditOut,
    Credentials,
    Registration,
    UserOut,
)
from empirica_server.security import (
    DUMMY_HASH,
    KEY_PREFIX,
    hash_password,
    new_token,
    token_digest,
    verify_password,
)

router = APIRouter(tags=["account"])


def _sign_in(db: Db, response: Response, cfg: Config, user: User) -> None:
    token, digest = new_token()
    db.execute(delete(LoginSession).where(LoginSession.expires_at <= now()))
    db.add(LoginSession(user_id=user.id, token_hash=digest,
                        expires_at=now() + timedelta(hours=cfg.session_hours)))
    response.set_cookie(COOKIE, token, max_age=cfg.session_hours * 3600, httponly=True,
                        secure=cfg.secure_cookies, samesite="strict", path="/")


@router.post("/auth/register", status_code=201)
def register(body: Registration, request: Request, response: Response, db: Db,
             cfg: Config) -> UserOut:
    """Create an account and sign in."""
    if not cfg.allow_signup:
        raise HTTPException(403, "sign-up is disabled on this server")
    email = body.email.lower()
    if db.scalar(select(User.id).where(User.email == email)):
        raise HTTPException(409, "an account with this email already exists")
    user = User(email=email, password_hash=hash_password(body.password))
    db.add(user)
    db.flush()
    _sign_in(db, response, cfg, user)
    audit(db, request, user, "account.registered", email)
    db.commit()
    return UserOut.model_validate(user)


@router.post("/auth/login")
def login(body: Credentials, request: Request, response: Response, db: Db,
          cfg: Config) -> UserOut:
    """Sign in with email and password.

    Failures are throttled per account and address, so a stranger cannot lock the owner out from
    elsewhere. A ten times higher limit per account slows guessing from many addresses.
    """
    email = body.email.lower()
    since = now() - timedelta(minutes=cfg.login_window_minutes)
    address = request.client.host if request.client else None
    recent = list(db.scalars(select(AuditEvent.address).where(
        AuditEvent.action == "account.login_failed", AuditEvent.subject == email,
        AuditEvent.created_at > since).limit(10 * cfg.login_attempts)))
    if len(recent) >= 10 * cfg.login_attempts or recent.count(address) >= cfg.login_attempts:
        raise HTTPException(429, "too many failed attempts; try again later")
    user = db.scalar(select(User).where(User.email == email))
    good = verify_password(body.password, user.password_hash if user else DUMMY_HASH)
    if user is None or not good or not user.is_active:
        audit(db, request, None, "account.login_failed", email)
        db.commit()
        raise HTTPException(401, "wrong email or password")
    _sign_in(db, response, cfg, user)
    audit(db, request, user, "account.login", email)
    db.commit()
    return UserOut.model_validate(user)


@router.post("/auth/logout", status_code=204)
def logout(request: Request, response: Response, db: Db, user: CurrentUser) -> None:
    cookie = request.cookies.get(COOKIE)
    if cookie:
        db.execute(delete(LoginSession).where(LoginSession.token_hash == token_digest(cookie)))
        db.commit()
    response.delete_cookie(COOKIE, path="/")


@router.get("/auth/me")
def me(user: CurrentUser) -> UserOut:
    return UserOut.model_validate(user)


@router.get("/api-keys")
def list_keys(db: Db, user: CurrentUser) -> list[ApiKeyOut]:
    rows = db.scalars(select(ApiKey).where(ApiKey.user_id == user.id)
                      .order_by(ApiKey.created_at.desc()))
    return [ApiKeyOut.model_validate(r) for r in rows]


@router.post("/api-keys", status_code=201)
def create_key(body: ApiKeyIn, request: Request, db: Db, user: CurrentUser) -> ApiKeyCreated:
    """Create a key for scripts. The token is returned once and cannot be recovered."""
    token, digest = new_token(KEY_PREFIX)
    key = ApiKey(user_id=user.id, name=body.name, prefix=token[:10], key_hash=digest)
    db.add(key)
    audit(db, request, user, "api_key.created", body.name)
    db.commit()
    return ApiKeyCreated(**ApiKeyOut.model_validate(key).model_dump(), token=token)


@router.delete("/api-keys/{key_id}", status_code=204)
def revoke_key(key_id: str, request: Request, db: Db, user: CurrentUser) -> None:
    key = db.get(ApiKey, key_id)
    if key is None or key.user_id != user.id:
        raise HTTPException(404, "API key not found")
    key.revoked_at = key.revoked_at or now()
    audit(db, request, user, "api_key.revoked", key.name)
    db.commit()


@router.get("/audit")
def audit_trail(db: Db, user: CurrentUser, limit: int = 100) -> list[AuditOut]:
    """Your own recent actions, newest first."""
    rows = db.scalars(select(AuditEvent).where(AuditEvent.user_id == user.id)
                      .order_by(AuditEvent.created_at.desc()).limit(min(max(limit, 1), 500)))
    return [AuditOut.model_validate(r) for r in rows]
