import io
import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from empirica_server.app import create_app
from empirica_server.manage import migrate
from empirica_server.settings import Settings
from empirica_server.worker import Worker

API = "/api/v1"
CSRF = {"x-requested-with": "tests"}
PASSWORD = "a long enough password"


@pytest.fixture
def make_settings(tmp_path):
    url = os.environ.get("EMPIRICA_TEST_DATABASE_URL") or f"sqlite:///{tmp_path}/t.db"
    if not url.startswith("sqlite"):  # a throwaway database: every test starts empty
        engine = create_engine(url, isolation_level="AUTOCOMMIT")
        with engine.connect() as c:
            c.execute(text("drop schema public cascade"))
            c.execute(text("create schema public"))
        engine.dispose()

    def build(**overrides):
        return Settings(_env_file=None, **{
            "environment": "test", "database_url": url,
            "storage_path": tmp_path / "blobs", "engine_twins": 5, "engine_candidates": 8,
            "job_timeout_seconds": 300, **overrides})
    return build


class Platform:
    """One server with a worker driven by hand."""

    def __init__(self, settings):
        migrate(settings)
        self.settings, self.app = settings, create_app(settings)
        self.worker = Worker(self.app.state.db, self.app.state.store, settings)

    def client(self, email="ada@example.com"):
        c = TestClient(self.app, headers=CSRF)
        r = c.post(f"{API}/auth/register", json={"email": email, "password": PASSWORD})
        assert r.status_code == 201, r.text
        return c

    def work(self, limit=50):
        done = 0
        while done < limit and self.worker.run_once():
            done += 1
        return done


@pytest.fixture
def platform(make_settings):
    return Platform(make_settings())


def loans(n, seed, flip=False):
    """Two informative columns; optionally wrong labels where both conditions hold."""
    rng = np.random.default_rng(seed)
    f = pd.DataFrame({"income": rng.normal(50, 10, n), "age": rng.normal(40, 8, n),
                      "debt": rng.normal(0, 1, n), "noise": rng.normal(size=n)})
    y = (0.15 * (f.income - 50) + f.debt + rng.normal(0, 0.4, n) > 0).astype(int)
    truth = y.copy()
    where = (f.age > 42) & (f.noise > -0.3)
    if flip:
        y = y.where(~where, 1 - y)
    f["late"] = y
    return f, truth.to_numpy()


def upload(c, project, name, frame, **form):
    raw = frame if isinstance(frame, bytes) else frame.to_csv(index=False).encode()
    return c.post(f"{API}/projects/{project}/datasets", data={"name": name, **form},
                  files={"file": (f"{name}.csv", io.BytesIO(raw), "text/csv")})


def ok(response):
    assert response.status_code < 300, response.text
    return response.json()
