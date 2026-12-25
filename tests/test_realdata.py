"""Real-row track, exercised on a stand-in file with the same columns (no network needed)."""

import numpy as np
import pandas as pd
import pytest

from empirica.benchmark import CaseConfig, make_case
from empirica.benchmark.realdata import REAL_SCENARIOS, RealWorld, fetch

SMALL = CaseConfig(n_train=1500, n_search=800, n_experiment=1000, n_verify=800, n_final=1000)
BY_NAME = {s.name: s for s in REAL_SCENARIOS}


@pytest.fixture(scope="module")
def csv(tmp_path_factory):
    rng = np.random.default_rng(0)
    n = 7000
    homes = rng.integers(50, 900, n)
    income = rng.lognormal(1.2, 0.4, n)
    rooms = homes * rng.uniform(3, 8, n)
    path = tmp_path_factory.mktemp("d") / "housing.csv"
    pd.DataFrame({
        "longitude": rng.uniform(-124, -114, n), "latitude": rng.uniform(32, 42, n),
        "housing_median_age": rng.integers(1, 52, n), "total_rooms": rooms,
        "total_bedrooms": rooms * rng.uniform(0.15, 0.3, n),
        "population": homes * rng.uniform(1.5, 5, n), "households": homes,
        "median_income": income,
        "median_house_value": 50_000 * income + rng.normal(0, 40_000, n),
    }).to_csv(path, index=False)
    return path


def _case(name, csv, seed=0):
    s = BY_NAME[name]
    return make_case(s, seed, SMALL, RealWorld(s, seed, csv))


def test_splits_are_disjoint_and_deterministic(csv):
    (env, truth), (again, _) = _case("none", csv), _case("none", csv)
    np.testing.assert_array_equal(env.data.x_train, again.data.x_train)
    # Longitude is continuous here and never altered by the background noise in training rows.
    train, final = env.data.x_train[:, 0], truth.x_final[:, 0]
    acquired = env.acquire_training(truth.where, 50)[0][:, 0]
    assert not set(train) & set(final)
    assert not set(acquired) & (set(train) | set(final))


def test_label_fault_is_visible_only_to_the_audit(csv):
    env, truth = _case("label_random", csv)
    rows = np.flatnonzero(truth.where.mask(env.data.x_train))
    assert (env.audit_training_labels(rows) != env.data.y_train[rows]).mean() > 0.2


def test_tampered_download_is_rejected(tmp_path):
    (tmp_path / "housing.csv").write_text("not the dataset")
    with pytest.raises(ValueError, match="unexpected hash"):
        fetch("housing", tmp_path)
