"""Sandbox limits, worker recovery, storage, configuration and the full investigation flow."""

import io
import json
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from conftest_server import API, Platform, loans, ok, upload
from sqlalchemy import select

from empirica.types import Slice
from empirica_server import sandbox
from empirica_server.db import Base, Experiment, Job, now
from empirica_server.jobs import attempt_alpha
from empirica_server.settings import Settings
from empirica_server.storage import LocalStore, S3Store, TooLarge
from empirica_server.tasks import _defuse, _undo_defuse
from empirica_server.worker import Worker

QUIET = {"on_progress": lambda _: None, "should_stop": lambda: False}


def _script(monkeypatch, body):
    """Run arbitrary test code under the real limits, in place of a task."""
    original = sandbox.subprocess.Popen

    def popen(command, **kw):
        fd = command[-1]
        code = f"import json,os,sys\nsend=lambda k,p: os.write({fd}, " \
               f"(json.dumps({{'kind':k,'payload':p}})+'\\n').encode())\n{body}"
        return original([command[0], "-c", code], **kw)

    monkeypatch.setattr(sandbox.subprocess, "Popen", popen)


def test_sandbox_child_sees_no_secrets(monkeypatch, tmp_path):
    monkeypatch.setenv("EMPIRICA_DATABASE_URL", "postgresql://user:secret@db/x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    _script(monkeypatch, "send('result', dict(os.environ))")
    o = sandbox.run_task("x", tmp_path, {}, timeout=20, memory_mb=1024, **QUIET)
    assert o.ok and "secret" not in json.dumps(o.result)
    assert o.result["HOME"] == str(tmp_path)


@pytest.mark.parametrize(("body", "kind"), [
    ("x = bytearray(900 << 20)", "memory"), ("while True: pass", "timeout"),
    ("import time; time.sleep(60)", "timeout"), ("os._exit(3)", "internal"),
    ("os.kill(os.getpid(), 11)", "internal"), ("raise RuntimeError('secret path')", "internal")])
def test_sandbox_contains_misbehaving_tasks(monkeypatch, tmp_path, body, kind):
    _script(monkeypatch, body)
    o = sandbox.run_task("x", tmp_path, {}, timeout=2, memory_mb=400, **QUIET)
    assert not o.ok and o.error_kind == kind
    assert "secret path" not in (o.error or "")


def test_sandbox_kills_grandchildren(monkeypatch, tmp_path):
    _script(monkeypatch, "import subprocess,time\n"
            f"subprocess.Popen(['sh','-c','sleep 3; touch {tmp_path}/survived'])\ntime.sleep(60)")
    sandbox.run_task("x", tmp_path, {}, timeout=1, memory_mb=1024, **QUIET)
    import time
    time.sleep(3.5)
    assert not (tmp_path / "survived").exists()


def test_cancelling_stops_a_running_job(platform, monkeypatch):
    c = platform.client()
    project = ok(c.post(f"{API}/projects", json={"name": "p"}))["id"]
    ok(upload(c, project, "d", loans(300, 0)[0]))
    job = ok(c.get(f"{API}/projects/{project}/jobs?active=true"))[0]
    ok(c.post(f"{API}/jobs/{job['id']}/cancel"))
    _script(monkeypatch, "import time; time.sleep(60)")
    platform.work()
    assert ok(c.get(f"{API}/projects/{project}/jobs"))[0]["status"] == "cancelled"
    assert ok(c.get(f"{API}/projects/{project}/datasets"))[0]["status"] == "cancelled"
    assert c.post(f"{API}/jobs/{job['id']}/cancel").status_code == 409


def test_job_of_a_dead_worker_is_picked_up_and_its_late_result_ignored(platform):
    c = platform.client()
    project = ok(c.post(f"{API}/projects", json={"name": "p"}))["id"]
    ok(upload(c, project, "d", loans(300, 0)[0]))
    dead = Worker(platform.app.state.db, platform.app.state.store, platform.settings)
    dead.name = "dead:1"
    job_id = dead.claim()
    assert platform.worker.claim() is None  # the lease is respected
    with platform.app.state.db.session() as s:
        s.get(Job, job_id).lease_until = now() - timedelta(seconds=1)
        s.commit()
    assert platform.work() == 1
    failure = sandbox.Outcome(False, None, "late", "data", {}, 0, 0)
    dead._finish(job_id, failure, Path("/nonexistent"), 0)
    job = ok(c.get(f"{API}/projects/{project}/jobs"))[0]
    assert (job["status"], job["attempts"]) == ("succeeded", 2)


def test_crashing_jobs_are_retried_then_given_up(platform, monkeypatch):
    c = platform.client()
    project = ok(c.post(f"{API}/projects", json={"name": "p"}))["id"]
    ok(upload(c, project, "d", loans(300, 0)[0]))
    _script(monkeypatch, "os._exit(1)")
    assert platform.work() == platform.settings.job_max_attempts
    d = ok(c.get(f"{API}/projects/{project}/datasets"))[0]
    assert d["status"] == "failed" and d["error"] == "the task ended unexpectedly"


def test_two_workers_never_run_the_same_job(platform):
    c = platform.client()
    project = ok(c.post(f"{API}/projects", json={"name": "p"}))["id"]
    for k in range(3):
        ok(upload(c, project, f"d{k}", b"a,b\n1,2\n3,4\n"))
    others = [Worker(platform.app.state.db, platform.app.state.store, platform.settings)
              for _ in range(4)]
    for k, w in enumerate(others):
        w.name = f"w{k}"
    claims = [w.claim() for w in others]
    assert len({x for x in claims if x}) == 3 and claims.count(None) == 1


def test_spreadsheet_guard_is_reversible():
    for v in ("=cmd()", "-other", "+1", "@x", "'quoted'", "plain", "", 3.5, -2):
        safe = _defuse(v)
        assert not (isinstance(safe, str) and safe[:1] in tuple("=+-@"))
        assert _undo_defuse(safe) == v


def test_local_storage_is_content_addressed_and_confined(tmp_path):
    store = LocalStore(tmp_path / "s")
    key, size = store.put(io.BytesIO(b"hello"), 10)
    assert (size, store.read(key)) == (5, b"hello")
    assert store.put(io.BytesIO(b"hello"), 10)[0] == key
    for bad in ("../../etc/passwd", "", key.upper(), key + "/..", key[:-1]):
        with pytest.raises(ValueError, match="invalid blob key"):
            store.read(bad)
    with pytest.raises(TooLarge):
        store.put(io.BytesIO(b"x" * 11), 10)
    assert len([f for f in (tmp_path / "s").rglob("*") if f.is_file()]) == 1


def test_s3_storage_round_trip(tmp_path, monkeypatch):
    moto = pytest.importorskip("moto")
    boto3 = pytest.importorskip("boto3")
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(k, "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with moto.mock_aws():
        boto3.client("s3").create_bucket(Bucket="empirica-test")
        store = S3Store("empirica-test")
        key, _ = store.put(io.BytesIO(b"hello"), 10)
        store.fetch(key, tmp_path / "f")
        assert (tmp_path / "f").read_bytes() == store.read(key) == b"hello"


def test_production_refuses_development_defaults():
    with pytest.raises(ValueError, match=r"PostgreSQL.*SECURE_COOKIES.*METRICS_TOKEN"):
        Settings(_env_file=None, environment="production")
    with pytest.raises(ValueError, match="S3_BUCKET"):
        Settings(_env_file=None, storage="s3")


def test_migrations_match_the_models(platform):
    with platform.app.state.db.engine.connect() as connection:
        context = MigrationContext.configure(connection)
        assert compare_metadata(context, Base.metadata) == []


def test_repair_attempts_share_one_error_budget():
    assert attempt_alpha(1) == 0.025
    assert sum(attempt_alpha(k) for k in range(1, 5000)) < 0.05


@pytest.fixture
def studied(platform):
    """A model trained on mislabelled data and an investigation with a chosen slice."""
    c = platform.client()
    project = ok(c.post(f"{API}/projects", json={"name": "p"}))["id"]
    train, truth = loans(1500, 1, flip=True)
    deploy, _ = loans(2500, 2)
    a, b = (ok(upload(c, project, n, f, target="late"))["id"]
            for n, f in (("train", train), ("deploy", deploy)))
    platform.work()
    m = ok(c.post(f"{API}/projects/{project}/models", json={
        "kind": "recipe", "name": "m", "training_dataset_id": a, "target": "late",
        "learner": {"family": "gradient_boosting"}}))["id"]
    platform.work()
    i = ok(c.post(f"{API}/projects/{project}/investigations", json={
        "name": "why", "model_id": m, "deployment_dataset_id": b}))["id"]
    platform.work()
    return platform, c, project, i, truth, deploy


def _detail(c, i):
    return ok(c.get(f"{API}/investigations/{i}"))


def _answer(c, m, frame):
    return c.post(f"{API}/measurements/{m['id']}/answer", files={
        "file": ("a.csv", frame.to_csv(index=False).encode(), "text/csv")})


def test_full_investigation_with_people_in_the_loop(studied):
    platform, c, project, i, truth, _ = studied
    d = _detail(c, i)
    assert d["status"] == "slices_ready"
    text = d["discovery"]["findings"][0]["description"]
    assert "age" in text and "noise" in text  # the true region, in the user's own column names
    assert c.post(f"{API}/investigations/{i}/start", json={"slice_index": 9}).status_code == 422
    ok(c.post(f"{API}/investigations/{i}/start", json={"budget": 28}))
    assert c.post(f"{API}/investigations/{i}/start", json={}).status_code == 409
    asked = []
    for _ in range(6):
        platform.work()
        d = _detail(c, i)
        if d["status"] != "awaiting_measurement":
            break
        m = next(x for x in d["measurements"] if x["status"] == "open")
        asked.append(m["experiment"])
        sheet = pd.read_csv(io.BytesIO(
            c.get(f"{API}/measurements/{m['id']}/template.csv").content))
        if m["experiment"] == "audit_labels":
            assert sheet["late"].isna().all()  # the recorded label must stay hidden
            if len([a for a in asked if a == "audit_labels"]) == 1:
                ok(_answer(c, m, sheet[["row_id"]].assign(late=7)))  # nonsense labels
                continue
            good = sheet.assign(late=truth[sheet["row_id"]])
            ok(_answer(c, m, good))
        elif m["experiment"] == "remeasure":
            for col in ("income", "age", "debt", "noise"):
                sheet[col] = sheet[f"recorded {col}"]
            ok(_answer(c, m, sheet))
        else:
            pool, _ = loans(40_000, 9)
            columns = ["income", "age", "debt", "noise"]
            where = Slice.from_list(d["discovery"]["findings"][0]["conditions"])
            inside = where.mask(pool[columns].to_numpy())
            ok(_answer(c, m, pool[inside].head(m["count"])))
    assert d["status"] == "completed", (asked, d["error"], d["measurements"])
    assert asked.count("audit_labels") == 2  # the bad file was rejected and asked for again
    conclusion = d["conclusion"]
    assert conclusion["leading"] == "training_label_corruption"
    assert conclusion["supported"], conclusion
    assert d["ledger_intact"] and all(e["status"] == "completed" for e in d["experiments"])

    ranking = ok(c.post(f"{API}/investigations/{i}/repairs/rank"))
    platform.work()
    ranking = ok(c.get(f"{API}/investigations/{i}/repairs"))[0]
    best = next(r for r in ranking["result"]["candidates"] if r["relevant"])
    assert best["repair"] == "use_deployment_slice"
    ok(c.post(f"{API}/investigations/{i}/repairs", json={"repair": best["repair"]}))
    platform.work()
    attempt = ok(c.get(f"{API}/investigations/{i}/repairs"))[1]
    assert attempt["result"]["decision"] == "accept", attempt["result"]["reasons"]
    model = ok(c.post(f"{API}/repairs/{attempt['id']}/adopt"))
    assert (model["kind"], model["version"]) == ("repaired", 2)
    assert ok(c.post(f"{API}/repairs/{attempt['id']}/adopt"))["id"] == model["id"]
    deployed = next(x for x in ok(c.get(f"{API}/projects/{project}/datasets"))
                    if x["name"] == "deploy")
    ok(c.post(f"{API}/models/{model['id']}/evaluations", json={"dataset_id": deployed["id"]}))
    platform.work()
    e = ok(c.get(f"{API}/models/{model['id']}/evaluations"))[0]
    assert e["status"] == "ready", e["error"]

    report = c.get(f"{API}/investigations/{i}/report").text
    for part in ("One cause is supported", "Provenance", "SHA-256", "chain intact", "accept"):
        assert part in report
    exported = c.get(f"{API}/investigations/{i}/report?format=json").json()
    assert exported["conclusion"]["ledger_head"] == conclusion["ledger_head"]
    assert {x["name"] for x in ok(c.get(f"{API}/projects/{project}/experiments"))} \
        == {x["name"] for x in d["experiments"]}

    # Editing a stored experiment must be visible.
    with platform.app.state.db.session() as s:
        row = s.scalars(select(Experiment)).first()
        row.record = {**row.record, "outcome": 0.999}
        s.commit()
    assert _detail(c, i)["ledger_intact"] is False


def test_declining_every_measurement_leads_to_an_honest_abstention(studied):
    platform, c, _, i, _, _ = studied
    ok(c.post(f"{API}/investigations/{i}/start", json={
        "unavailable": ["audit_labels", "remeasure", "acquire_train"], "budget": 28}))
    platform.work()
    d = _detail(c, i)
    assert d["status"] == "completed" and not d["measurements"]
    assert not d["conclusion"]["supported"] and d["conclusion"]["claim"] is None
    credible = {x["cause"] for x in d["conclusion"]["causes"] if x["credible"]}
    assert "training_label_corruption" in credible


def test_external_predictions_support_discovery_and_monitoring_only(platform):
    c = platform.client()
    project = ok(c.post(f"{API}/projects", json={"name": "p"}))["id"]
    f, _ = loans(1500, 3)
    where = f.age > 45
    f["p"] = (f.late * 0.8 + 0.1).where(~where, 0.9 - f.late * 0.8)
    f["channel"] = ["web", "phone", "shop"] * 500
    d = ok(upload(c, project, "scored", f, target="late"))["id"]
    platform.work()
    m = ok(c.post(f"{API}/projects/{project}/models", json={
        "kind": "predictions", "name": "external", "target": "late", "probability_column": "p"}))
    i = ok(c.post(f"{API}/projects/{project}/investigations", json={
        "name": "i", "model_id": m["id"], "deployment_dataset_id": d}))["id"]
    platform.work()
    found = _detail(c, i)
    assert found["status"] == "slices_ready"
    assert "age" in found["discovery"]["findings"][0]["description"]
    r = c.post(f"{API}/investigations/{i}/start", json={})
    assert r.status_code == 422 and "discovery only" in r.text
    mo = ok(c.post(f"{API}/projects/{project}/monitors", json={
        "name": "mo", "model_id": m["id"], "reference_dataset_id": d}))["id"]
    moved = ok(upload(c, project, "moved", f.assign(income=f.income + 25), target="late"))["id"]
    platform.work()
    ok(c.post(f"{API}/monitors/{mo}/batches", json={"dataset_id": moved}))
    platform.work()
    alerts = ok(c.get(f"{API}/projects/{project}/alerts"))
    assert [a["kind"] for a in alerts] == ["drift"] and "income" in alerts[0]["message"]
    assert ok(c.post(f"{API}/alerts/{alerts[0]['id']}/acknowledge"))["acknowledged_at"]


def test_demo_project_is_ready_to_investigate(make_settings):
    p = Platform(make_settings(max_active_jobs_per_user=20))
    c = p.client()
    project = ok(c.post(f"{API}/demo"))["project"]["id"]
    p.work()
    assert all(d["status"] == "ready" for d in ok(c.get(f"{API}/projects/{project}/datasets")))
    models = {m["kind"]: m for m in ok(c.get(f"{API}/projects/{project}/models"))}
    assert models["recipe"]["status"] == "ready"
    forecast = ok(c.get(f"{API}/models/{models['forecast']['id']}"))["metrics"]
    assert forecast["failing_periods"], "the planted disruption should be found"
