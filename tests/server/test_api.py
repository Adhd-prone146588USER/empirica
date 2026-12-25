"""Accounts, access control, validation and the HTTP surface."""

import pytest
from conftest_server import API, CSRF, PASSWORD, Platform, loans, ok, upload
from fastapi.testclient import TestClient

from empirica_server.db import User
from empirica_server.security import hash_password, verify_password


def test_passwords_are_salted_and_verified():
    a, b = hash_password("secret"), hash_password("secret")
    assert a != b and "secret" not in a
    assert verify_password("secret", a) and not verify_password("Secret", a)
    assert not verify_password("x", "garbage") and not verify_password("x", "md5$1$1$1$a$b")


def test_sign_up_sign_out_and_back_in(platform):
    c = platform.client()
    assert ok(c.get(f"{API}/auth/me"))["email"] == "ada@example.com"
    cookie = c.cookies["empirica_session"]
    assert c.post(f"{API}/auth/logout").status_code == 204
    c.cookies.set("empirica_session", cookie)  # a stolen, logged-out cookie is useless
    assert c.get(f"{API}/auth/me").status_code == 401
    r = c.post(f"{API}/auth/login", json={"email": "ADA@example.com", "password": PASSWORD})
    header = r.headers["set-cookie"].lower()
    assert "httponly" in header and "samesite=strict" in header
    with platform.app.state.db.session() as s:
        assert PASSWORD not in s.query(User).one().password_hash


def test_weak_or_duplicate_registration_is_refused_without_echoing_secrets(platform):
    c = platform.client()
    r = c.post(f"{API}/auth/register", json={"email": "b@example.com", "password": "hunter2"})
    assert r.status_code == 422 and "hunter2" not in r.text
    r = c.post(f"{API}/auth/register", json={"email": "ada@example.com", "password": PASSWORD})
    assert r.status_code == 409


def test_login_failures_are_throttled(make_settings):
    p = Platform(make_settings(login_attempts=3))
    p.client()
    c = TestClient(p.app)
    bad = {"email": "ada@example.com", "password": "wrong"}
    assert [c.post(f"{API}/auth/login", json=bad).status_code for _ in range(4)] \
        == [401, 401, 401, 429]
    good = {"email": "ada@example.com", "password": PASSWORD}
    assert c.post(f"{API}/auth/login", json=good).status_code == 429


def test_signup_can_be_disabled(make_settings):
    p = Platform(make_settings(allow_signup=False))
    r = TestClient(p.app).post(f"{API}/auth/register",
                               json={"email": "a@example.com", "password": PASSWORD})
    assert r.status_code == 403


def test_cookie_requests_need_the_csrf_header(platform):
    c = platform.client()
    bare = TestClient(platform.app, cookies=dict(c.cookies))
    assert bare.get(f"{API}/projects").status_code == 200
    assert bare.post(f"{API}/projects", json={"name": "x"}).status_code == 403
    assert bare.post(f"{API}/projects", json={"name": "x"}, headers=CSRF).status_code == 201


def test_api_keys_work_once_shown_and_die_when_revoked(platform):
    c = platform.client()
    key = ok(c.post(f"{API}/api-keys", json={"name": "script"}))
    script = TestClient(platform.app, headers={"authorization": f"Bearer {key['token']}"})
    ok(script.post(f"{API}/projects", json={"name": "from a script"}))  # no CSRF header needed
    listed = ok(c.get(f"{API}/api-keys"))[0]
    assert "token" not in listed and listed["last_used_at"]
    assert c.delete(f"{API}/api-keys/{key['id']}").status_code == 204
    assert script.get(f"{API}/projects").status_code == 401
    forged = TestClient(platform.app, headers={"authorization": "Bearer emp_nonsense"})
    assert forged.get(f"{API}/projects").status_code == 401


def _paths(spec):
    for path, methods in spec["paths"].items():
        for method in methods:
            yield method.upper(), path


def test_every_api_route_requires_sign_in(platform):
    public = {f"{API}/auth/register", f"{API}/auth/login", f"{API}/capabilities"}
    c = TestClient(platform.app, headers=CSRF)
    checked = 0
    for method, path in _paths(platform.app.openapi()):
        if not path.startswith(API) or path in public:
            continue
        url = path
        for part in path.split("/"):
            if part.startswith("{"):
                url = url.replace(part, "0" * 32)
        assert c.request(method, url).status_code == 401, f"{method} {path}"
        checked += 1
    assert checked > 35


def test_one_user_can_never_reach_anothers_data(platform):
    ada, eve = platform.client(), platform.client("eve@example.com")
    project = ok(ada.post(f"{API}/projects", json={"name": "private"}))["id"]
    d = ok(upload(ada, project, "d", loans(300, 0)[0], target="late"))["id"]
    reference = ok(upload(ada, project, "r", loans(300, 1)[0], target="late"))["id"]
    platform.work()
    m = ok(ada.post(f"{API}/projects/{project}/models", json={
        "kind": "recipe", "name": "m", "training_dataset_id": d, "target": "late",
        "learner": {"family": "logistic_regression"}}))["id"]
    platform.work()
    i = ok(ada.post(f"{API}/projects/{project}/investigations", json={
        "name": "i", "model_id": m, "deployment_dataset_id": d}))["id"]
    mo = ok(ada.post(f"{API}/projects/{project}/monitors", json={
        "name": "mo", "model_id": m, "reference_dataset_id": reference}))["id"]
    ids = {"project_id": project, "dataset_id": d, "model_id": m, "investigation_id": i,
           "monitor_id": mo}
    tried = 0
    for method, path in _paths(platform.app.openapi()):
        names = [p[1:-1] for p in path.split("/") if p.startswith("{")]
        if not names or any(n not in ids for n in names):
            continue
        body = {"name": "x", "model_id": m, "deployment_dataset_id": d, "dataset_id": d,
                "reference_dataset_id": d, "repair": "raise_capacity"}
        allowed = {"/start": {}, "/repairs": {"repair": "raise_capacity"},
                   "/evaluations": {"dataset_id": d}, "/batches": {"dataset_id": d}}
        payload = next((v for k, v in allowed.items() if path.endswith(k)), None)
        if payload is None:
            payload = {k: body[k] for k in (
                ("name", "model_id", "deployment_dataset_id") if "investigations" in path else
                ("name", "model_id", "reference_dataset_id"))}
        if path.endswith("/models"):
            payload = {"kind": "predictions", "name": "x", "target": "y",
                       "probability_column": "p"}
        url = path.format(**ids)
        if path.endswith("/datasets") and method == "POST":
            r = upload(eve, project, "x", loans(300, 0)[0])
        else:
            r = eve.request(method, url, json=payload if method == "POST" else None)
        assert r.status_code == 404, f"{method} {path}: {r.status_code} {r.text}"
        tried += 1
    assert tried >= 25
    assert ok(eve.get(f"{API}/projects")) == []
    # Nor by mixing ids across projects she does own.
    hers = ok(eve.post(f"{API}/projects", json={"name": "hers"}))["id"]
    r = eve.post(f"{API}/projects/{hers}/investigations", json={
        "name": "x", "model_id": m, "deployment_dataset_id": d})
    assert r.status_code == 404


def test_uploads_are_validated(make_settings):
    p = Platform(make_settings(max_upload_mb=1, max_rows=100))
    c = p.client()
    project = ok(c.post(f"{API}/projects", json={"name": "p"}))["id"]
    assert c.post(f"{API}/projects/{project}/datasets", data={"name": "x"},
                  files={"file": ("model.pkl", b"abc")}).status_code == 415
    assert upload(c, project, "x", b"a,b\n\0\0\n").status_code == 415
    assert upload(c, project, "x", b"a,b\n" + b"1,2\n" * 400_000).status_code == 413
    assert upload(c, project, "x", b"a\n1\n", kind="timeseries").status_code == 422
    assert upload(c, project, "../../etc/passwd", b"a,b\n1,2\n").status_code == 201
    upload(c, project, "long", b"a,b\n" + b"1,2\n" * 101)
    p.work()
    rows = {d["name"]: d for d in ok(c.get(f"{API}/projects/{project}/datasets"))}
    assert rows["../../etc/passwd"]["status"] == "ready"  # only a label, never a path
    assert rows["long"]["status"] == "failed" and "more than 100 rows" in rows["long"]["error"]
    stored = [f.name for f in p.settings.storage_path.rglob("*") if f.is_file()]
    assert all(len(n) == 64 for n in stored)


def test_repeated_names_make_versions_and_used_datasets_cannot_vanish(platform):
    c = platform.client()
    project = ok(c.post(f"{API}/projects", json={"name": "p"}))["id"]
    a = ok(upload(c, project, "d", loans(300, 0)[0], target="late"))
    b = ok(upload(c, project, "d", loans(300, 1)[0], target="late"))
    assert (a["version"], b["version"]) == (1, 2) and a["blob"] != b["blob"]
    platform.work()
    ok(c.post(f"{API}/projects/{project}/models", json={
        "kind": "recipe", "name": "m", "training_dataset_id": a["id"], "target": "late",
        "learner": {"family": "logistic_regression"}}))
    assert c.delete(f"{API}/datasets/{a['id']}").status_code == 409
    assert c.delete(f"{API}/datasets/{b['id']}").status_code == 204


def test_quotas_are_enforced(make_settings):
    p = Platform(make_settings(max_active_jobs_per_user=2, max_storage_mb_per_user=1))
    c = p.client()
    project = ok(c.post(f"{API}/projects", json={"name": "p"}))["id"]
    big = b"a,b\n" + b"1,2\n" * 200_000  # about 0.8 MB
    assert upload(c, project, "one", big).status_code == 201
    assert upload(c, project, "two", big).status_code == 413
    assert upload(c, project, "three", b"a,b\n1,2\n").status_code == 201
    assert upload(c, project, "four", b"a,b\n1,2\n").status_code == 429


@pytest.mark.parametrize(("learner", "status"), [
    ({"family": "gradient_boosting", "max_iter": 10**9}, 422), ({"family": "os.system"}, 422),
    ({}, 422), ({"family": "gradient_boosting"}, 201)])
def test_only_known_bounded_recipes_are_accepted(platform, learner, status):
    c = platform.client()
    project = ok(c.post(f"{API}/projects", json={"name": "p"}))["id"]
    d = ok(upload(c, project, "d", loans(300, 0)[0], target="late"))["id"]
    platform.work()
    r = c.post(f"{API}/projects/{project}/models", json={
        "kind": "recipe", "name": "m", "training_dataset_id": d, "target": "late",
        "learner": learner})
    assert r.status_code == status


def test_errors_are_safe_and_traceable(platform):
    c = platform.client()
    r = c.get(f"{API}/projects/{'0' * 32}")
    assert r.status_code == 404 and r.json()["request_id"] == r.headers["x-request-id"]
    crash = TestClient(platform.app, raise_server_exceptions=False, headers=CSRF,
                       cookies=dict(c.cookies))
    platform.app.state.store = None
    r = crash.post(f"{API}/demo")
    assert r.status_code == 500 and r.json()["detail"] == "internal error"
    assert "Traceback" not in r.text


def test_security_headers_health_and_metrics(make_settings):
    p = Platform(make_settings(metrics_token="t0ken"))
    c = TestClient(p.app)
    r = c.get("/healthz")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'none'" in r.headers["content-security-policy"]
    assert c.get("/readyz").status_code == 200
    assert c.get("/metrics").status_code == 401
    r = c.get("/metrics", headers={"authorization": "Bearer t0ken"})
    assert 'empirica_jobs{status="queued"} 0.0' in r.text


def test_readiness_fails_before_migration(tmp_path, make_settings):
    from empirica_server.app import create_app
    s = make_settings(database_url=f"sqlite:///{tmp_path}/empty.db")
    assert TestClient(create_app(s)).get("/readyz").status_code == 503


def test_actions_leave_an_audit_trail(platform):
    c = platform.client()
    ok(c.post(f"{API}/projects", json={"name": "p"}))
    c.post(f"{API}/api-keys", json={"name": "k"})
    actions = [e["action"] for e in ok(c.get(f"{API}/audit"))]
    assert actions == ["api_key.created", "project.created", "account.registered"]
