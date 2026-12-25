"""Regressions found by the independent review before 1.0."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from conftest_server import API, CSRF, Platform, loans, ok, upload
from fastapi.testclient import TestClient
from sqlalchemy import select

from empirica.discovery import DiscoveryConfig, search_slices
from empirica.repair import MIN_GROUP, audit_groups
from empirica.tabular import DataError, Limits, binary_target, profile, read_table
from empirica.types import Condition, Slice
from empirica_server import sandbox
from empirica_server.db import Investigation, Job, Repair
from empirica_server.garbage import collect
from empirica_server.jobs import next_trial
from empirica_server.settings import Settings
from empirica_server.tasks import MISSING, Inputs, MeasurementRejected, UploadedSite

QUIET = {"on_progress": lambda _: None, "should_stop": lambda: False}


def _project(c):
    return ok(c.post(f"{API}/projects", json={"name": "p"}))["id"]


def _model(platform, c, project, dataset, family="logistic_regression"):
    m = ok(c.post(f"{API}/projects/{project}/models", json={
        "kind": "recipe", "name": "m", "training_dataset_id": dataset, "target": "late",
        "learner": {"family": family}}))["id"]
    platform.work()
    return m


def test_audit_groups_are_never_empty():
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.random(500) < 0.7, np.ones(500), rng.random(500) < 0.01,
                         rng.normal(size=500)]).astype(float)
    groups = audit_groups(x, Slice((Condition(3, ">", 0.0),)))
    assert all(m.sum() >= MIN_GROUP for m in groups.values())
    assert {"x0_low", "x0_high", "x3_low", "x3_high"} <= set(groups)
    np.testing.assert_array_equal(groups["x0_high"], x[:, 0] == 1)
    assert "x1_low" not in groups and "x2_high" not in groups


@pytest.mark.parametrize(("text", "message"), [
    ("a,b,y\n10,1,2,0\n11,3,4,1\n", "more fields"), ("a,b,y\n1,2,0,\n3,4,1,\n", "more fields"),
    ("x,x,y\n1,2,0\n", "unique"), ("x,y\ninf,0\n1,1\n", "infinite"),
    ("x,y\n1e308,0\n1,1\n", "large")])
def test_ambiguous_tables_are_refused(tmp_path, text, message):
    (tmp_path / "f.csv").write_text(text)
    with pytest.raises(DataError, match=message):
        read_table(tmp_path / "f.csv", Limits())


def test_one_outcome_is_enough_when_the_classes_are_known():
    s = pd.Series([0, 0], name="t")
    assert binary_target(s, "1", ["0", "1"])[0].tolist() == [0, 0]
    with pytest.raises(DataError, match="does not know: '2'"):
        binary_target(pd.Series([0, 2], name="t"), "1", ["0", "1"])
    assert profile(pd.DataFrame({"a": [1.5, 2.5], "t": [0, 0]}), "t")["target_rate"] is None


def test_wide_data_is_screened_and_still_searched():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1500, 150))
    err = (rng.random(1500) < np.where((x[:, 90] > 0.3) & (x[:, 140] > 0), 0.8, 0.1)).astype(float)
    best, _ = search_slices(x, err)[0]
    assert {c.feature for c in best.conditions} == {90, 140}
    narrow = x[:, :12]
    assert search_slices(narrow, err) \
        == search_slices(narrow, err, DiscoveryConfig(max_features=12))


@pytest.fixture
def site(tmp_path):
    rng = np.random.default_rng(0)
    f, _ = loans(400, 0)
    f["row_id"], f["region"] = np.arange(400) + 7, rng.choice(["-north", "south"], 400)
    f.to_csv(tmp_path / "training.csv", index=False)
    f.to_csv(tmp_path / "deployment.csv", index=False)
    spec = {"target": "late", "positive": "1", "classes": ["0", "1"],
            "features": ["income", "region", "row_id"], "learner": {"family": "gradient_boosting"}}
    return UploadedSite(Inputs(tmp_path, spec, Limits()), {"remeasure"}), f


def _remeasured(site, frame):
    inputs = site.inputs
    frame.to_csv(inputs.directory / "answer_remeasure.csv", index=False)
    return site.remeasure_deployment(np.arange(5))


def test_unfilled_remeasurement_is_refused_not_read_as_corruption(site):
    site, f = site
    key = site.inputs.row_key
    assert key == "empirica_row_id"  # the user's own row_id column stays untouched
    rows = f.iloc[site.inputs.splits["experiment"][:5]]
    full = rows[["income", "region", "row_id"]].assign(**{key: range(5)})
    truth = site.inputs.encoder.transform(rows)
    np.testing.assert_allclose(_remeasured(site, full), truth)
    with pytest.raises(MeasurementRejected, match="5 cells of 'income' are empty"):
        _remeasured(site, full.assign(income=np.nan))
    given = full.assign(income=[MISSING, *full["income"].iloc[1:].astype(str)])
    got = _remeasured(site, given)
    assert got[0, 0] == pytest.approx(f["income"].median())  # really missing: imputed
    np.testing.assert_allclose(got[1:], truth[1:])


def test_simultaneous_starts_run_once(platform, monkeypatch):
    """Both requests pass the status check before either has written."""
    c = platform.client()
    project = _project(c)
    d = ok(upload(c, project, "d", loans(300, 0)[0], target="late"))["id"]
    platform.work()
    m = _model(platform, c, project, d)
    i = ok(c.post(f"{API}/projects/{project}/investigations", json={
        "name": "i", "model_id": m, "deployment_dataset_id": d}))["id"]
    platform.work()
    with platform.app.state.db.session() as s:
        row = s.get(Investigation, i)
        row.status = "slices_ready"
        row.discovery = {"overall_error": 0.2, "findings": [{
            "confirmed": True, "description": "x", "conditions": []}]}
        s.commit()
    from empirica_server import routes_investigations as routes
    original, nested = routes.check_job_quota, []

    def interleave(db, user, cfg):
        if not nested:
            nested.append(None)
            db.commit()  # release the read transaction, as two real connections would
            nested[0] = c.post(f"{API}/investigations/{i}/start", json={}).status_code
        original(db, user, cfg)

    monkeypatch.setattr(routes, "check_job_quota", interleave)
    outer = c.post(f"{API}/investigations/{i}/start", json={}).status_code
    assert (nested, outer) == ([200], 409)
    with platform.app.state.db.session() as s:
        assert len(s.scalars(select(Job).where(Job.kind == "investigate")).all()) == 1


def test_trials_are_counted_across_investigations_of_the_same_file(platform):
    c = platform.client()
    project, other = _project(c), _project(c)
    f = loans(300, 0)[0]
    a, b = (ok(upload(c, p, "d", f, target="late"))["id"] for p in (project, other))
    different = ok(upload(c, project, "e", loans(300, 1)[0], target="late"))["id"]
    platform.work()
    m = _model(platform, c, project, a)
    with platform.app.state.db.session() as s:
        rows = [Investigation(project_id=p, name="i", model_id=m, deployment_dataset_id=d)
                for p, d in ((project, a), (other, b), (project, different))]
        s.add_all(rows)
        s.flush()
        assert [next_trial(s, i) for i in rows] == [1, 1, 1]
        s.add(Repair(investigation_id=rows[0].id, attempt=1, trial=1, name="raise_capacity"))
        s.flush()
        assert [next_trial(s, i) for i in rows] == [2, 2, 1]


def test_oversized_and_anonymous_bodies_are_refused_early(make_settings):
    p = Platform(make_settings(max_upload_mb=1))
    anonymous = TestClient(p.app, headers=CSRF)
    r = anonymous.post(f"{API}/projects/x/datasets", files={"file": ("a.csv", b"a,b\n")})
    assert r.status_code == 401
    assert anonymous.post(f"{API}/auth/login", content=b"x" * (2 << 20),
                          headers={"content-type": "application/json"}).status_code == 413

    def chunks():  # no declared length
        for _ in range(40):
            yield b"x" * (1 << 16)

    assert anonymous.post(f"{API}/auth/login", content=chunks(),
                          headers={"content-type": "application/json"}).status_code in (400, 413)


def test_owner_is_not_locked_out_by_strangers(make_settings):
    p = Platform(make_settings(login_attempts=2))
    p.client()
    stranger = TestClient(p.app, client=("203.0.113.9", 1))
    bad = {"email": "ada@example.com", "password": "wrong"}
    good = {"email": "ada@example.com", "password": "a long enough password"}
    assert [stranger.post(f"{API}/auth/login", json=bad).status_code for _ in range(3)] \
        == [401, 401, 429]
    assert TestClient(p.app).post(f"{API}/auth/login", json=good).status_code == 200


def test_batch_with_one_outcome_and_training_data_as_reference(platform):
    c = platform.client()
    project = _project(c)
    names = {n: ok(upload(c, project, n, f, target="late"))["id"] for n, f in (
        ("train", loans(400, 0)[0]), ("ref", loans(400, 1)[0]),
        ("quiet", loans(900, 2)[0].query("late == 0").head(200)))}
    platform.work()
    m = _model(platform, c, project, names["train"])
    r = c.post(f"{API}/projects/{project}/monitors", json={
        "name": "x", "model_id": m, "reference_dataset_id": names["train"]})
    assert r.status_code == 422 and "trained on this data" in r.text
    monitor = ok(c.post(f"{API}/projects/{project}/monitors", json={
        "name": "x", "model_id": m, "reference_dataset_id": names["ref"]}))["id"]
    ok(c.post(f"{API}/monitors/{monitor}/batches", json={"dataset_id": names["quiet"]}))
    platform.work()
    batch = ok(c.get(f"{API}/monitors/{monitor}"))["batches"][0]
    assert batch["status"] == "ready" and batch["result"]["labelled"], batch["error"]
    ok(c.post(f"{API}/models/{m}/evaluations", json={"dataset_id": names["train"]}))
    platform.work()
    assert "fitted on" in ok(c.get(f"{API}/models/{m}/evaluations"))[0]["result"]["source"]


def test_unreferenced_files_are_removed_and_shared_ones_kept(platform):
    c = platform.client()
    project = _project(c)
    a, _, b = (ok(upload(c, project, n, f))["id"] for n, f in (
        ("a", b"x,y\n1,2\n"), ("same", b"x,y\n1,2\n"), ("b", b"x,y\n3,4\n")))
    platform.work()
    for d in (a, b):
        assert c.delete(f"{API}/datasets/{d}").status_code == 204
    state = platform.app.state
    with state.db.session() as s:
        assert collect(s, state.store) == 0  # still within the grace period
        assert collect(s, state.store, timedelta(seconds=-5)) == 1
    left = [f for f in platform.settings.storage_path.rglob("*") if f.is_file()]
    assert len(left) == 1 and left[0].read_bytes() == b"x,y\n1,2\n"


def test_failed_investigation_keeps_its_checkpoint(platform, monkeypatch):
    c = platform.client()
    project = _project(c)
    d = ok(upload(c, project, "d", loans(300, 0)[0], target="late"))["id"]
    platform.work()
    m = _model(platform, c, project, d)
    with platform.app.state.db.session() as s:
        i = Investigation(project_id=project, name="i", model_id=m, deployment_dataset_id=d,
                          status="queued", slice_index=0, config={"budget": 20},
                          discovery={"findings": [{"conditions": [], "description": "x"}]})
        s.add(i)
        s.flush()
        owner = s.scalar(select(Job.user_id))
        s.add(Job(project_id=project, user_id=owner, kind="investigate", subject_id=i.id))
        s.commit()
        key = i.id

    def times_out(task, directory, params, **_):
        (directory / "out").mkdir()
        (directory / "out" / "checkpoint.npz").write_bytes(b"simulations")
        return sandbox.Outcome(False, None, "stopped", "timeout", {}, 0, 0)

    monkeypatch.setattr("empirica_server.worker.run_task", times_out)
    platform.work()
    with platform.app.state.db.session() as s:
        i = s.get(Investigation, key)
        assert i.status == "failed"
        assert platform.app.state.store.read(i.checkpoint) == b"simulations"


def test_dead_child_with_live_helpers_does_not_block_the_worker(monkeypatch, tmp_path):
    original = sandbox.subprocess.Popen
    code = "import os,subprocess; subprocess.Popen(['sleep','60'], pass_fds=({fd},)); os._exit(9)"

    def popen(command, **kw):
        return original([command[0], "-c", code.format(fd=command[-1])], **kw)

    monkeypatch.setattr(sandbox.subprocess, "Popen", popen)
    import time
    start = time.monotonic()
    o = sandbox.run_task("x", tmp_path, {}, timeout=30, memory_mb=1024, **QUIET)
    assert o.error_kind == "internal" and time.monotonic() - start < 10


def test_odd_inputs_get_a_clear_refusal(platform):
    c = platform.client()
    assert c.post(f"{API}/projects", json={"name": "a\0b"}).status_code == 422
    project = _project(c)
    late_nul = b"a,b\n" + b"1,2\n" * 5000 + b"\0"
    assert upload(c, project, "x", late_nul).status_code == 415
    d = ok(upload(c, project, "d", loans(300, 0)[0], target="late"))["id"]
    platform.work()
    assert c.post(f"{API}/projects/{project}/models", json={
        "kind": "recipe", "name": "m", "training_dataset_id": d, "target": "late",
        "learner": {"family": []}}).status_code == 422


def test_api_page_is_absent_in_production(make_settings):
    from empirica_server.app import create_app
    s = Settings(_env_file=None, environment="production", secure_cookies=True,
                 metrics_token="t", database_url="postgresql+psycopg://u:p@localhost/x",
                 storage_path=make_settings().storage_path)
    assert TestClient(create_app(s)).get("/api/docs").status_code == 404
    r = TestClient(create_app(make_settings())).get("/api/docs")
    assert "cdn.jsdelivr.net" in r.headers["content-security-policy"]


def test_verification_with_a_mostly_one_column(make_settings):
    """End to end through the sandbox: results must be valid JSON."""
    p = Platform(make_settings())
    c = p.client()
    project = _project(c)
    rng = np.random.default_rng(0)
    train, deploy = (loans(n, k, flip=flip)[0].assign(
        region=rng.choice(["north", "south"], n, p=[0.7, 0.3]))
        for n, k, flip in ((1200, 1, True), (2000, 2, False)))
    a, b = (ok(upload(c, project, n, f, target="late"))["id"]
            for n, f in (("train", train), ("deploy", deploy)))
    p.work()
    m = _model(p, c, project, a, "gradient_boosting")
    where = Slice((Condition(1, ">", 42.0),)).to_list()
    with p.app.state.db.session() as s:
        i = Investigation(project_id=project, name="i", model_id=m, deployment_dataset_id=b,
                          status="completed", slice_index=0,
                          discovery={"findings": [{"conditions": where, "description": "x"}]},
                          conclusion={"suspect_feature": 0, "relevant_repairs": [],
                                      "ledger_head": "", "verdict": "v", "leading": "l"})
        s.add(i)
        s.commit()
        key = i.id
    ok(c.post(f"{API}/investigations/{key}/repairs", json={"repair": "use_deployment_slice"}))
    p.work()
    r = ok(c.get(f"{API}/investigations/{key}/repairs"))[0]
    assert r["status"] == "ready", r["error"]
    assert {"region=north, lower half", "region=north, upper half"} \
        <= {g["label"] for g in r["result"]["groups"]}
