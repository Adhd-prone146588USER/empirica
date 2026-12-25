"""Tabular handling, metrics, monitoring and time series."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom
from sklearn.metrics import roc_auc_score

from empirica.metrics import classification_report, wilson
from empirica.monitoring import benjamini_hochberg, compare_batch, psi
from empirica.tabular import (
    DataError,
    Encoder,
    Limits,
    binary_target,
    column_type,
    profile,
    read_table,
)
from empirica.timeseries import ForecastConfig, backtest, failing_periods
from empirica.types import Condition, Slice

# --- tables --------------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "message"), [
    ("", "could not be read"), ("a,b\n", "no rows"), ("a,a.1,\n1,2,3\n", "needs a name"),
    ("a,b\n1,2\n3,4\n5,6\n7,8\n", "more than 3 rows"), ("a,b,c\n1,2,3\n", "more than 2 columns"),
    ('a,b\n"1,2\n', "could not be read"), (f"{'x' * 200},b\n1,2\n", "limited to")])
def test_bad_files_are_refused_with_a_reason(tmp_path, text, message):
    (tmp_path / "f.csv").write_text(text)
    with pytest.raises(DataError, match=message):
        read_table(tmp_path / "f.csv", Limits(max_rows=3, max_columns=2 if "c" in text else 3))


def test_binary_garbage_is_refused(tmp_path):
    (tmp_path / "f.csv").write_bytes(bytes(range(128, 256)) * 10)
    with pytest.raises(DataError, match="UTF-8"):
        read_table(tmp_path / "f.csv")


def test_target_labels_agree_across_representations():
    assert binary_target(pd.Series([0, 1, 1]))[1] == "1"
    assert binary_target(pd.Series([0.0, 1.0]), "1")[0].tolist() == [0, 1]
    assert binary_target(pd.Series([True, False]), "1")[0].tolist() == [1, 0]
    y, positive = binary_target(pd.Series(["no", "yes"]))
    assert y.tolist() == [0, 1] and positive == "yes"
    for bad in ([1, 1], [1, 2, 3], [1, None]):
        with pytest.raises(DataError):
            binary_target(pd.Series(bad, name="t"))
    with pytest.raises(DataError, match="does not appear"):
        binary_target(pd.Series(["a", "b"]), "c")


def test_encoder_handles_mixed_columns_and_unseen_values():
    n = 200
    rng = np.random.default_rng(0)
    train = pd.DataFrame({
        "num": np.where(rng.random(n) < 0.1, np.nan, rng.normal(size=n)),
        "cat": rng.choice(["a", "b"], n), "many": rng.choice([f"v{i}" for i in range(30)], n),
        "text": [f"unique text {i}" for i in range(n)], "empty": np.nan})
    e = Encoder.fit(train, list(train.columns))
    assert e.names == ("num", "num is missing", "cat=a", "cat=b", "many (frequency)")
    new = pd.DataFrame({"num": [np.nan, np.inf], "cat": ["zzz", None], "many": ["new", "v1"],
                        "text": ["", ""], "empty": [1, 2]})
    x = e.transform(new)
    assert np.isfinite(x).all()
    assert x[0].tolist() == [pytest.approx(train["num"].median()), 1, 0, 0, 0]
    with pytest.raises(DataError, match="should be numeric"):
        e.transform(new.assign(num=["oops", 1]))
    with pytest.raises(DataError, match="missing from this dataset"):
        e.transform(new.drop(columns="cat"))
    with pytest.raises(DataError, match="no usable feature"):
        Encoder.fit(train, ["text", "empty"])


def test_profile_reports_what_is_there():
    f = pd.DataFrame({"x": [1.0, 2.0, np.nan, 4.0] * 10, "c": ["u", "v"] * 20,
                      "y": [0, 1] * 20})
    p = profile(f, "y")
    x, c, y = p["columns"]
    assert (x["type"], c["type"], y["type"]) == ("numeric", "categorical", "boolean")
    assert x["missing"] == 10 and sum(x["histogram"]["counts"]) == 30
    assert {g["group"]: g["rate"] for g in c["target_by_group"]} == {"u": 0.0, "v": 1.0}
    assert p["target_rate"] == 0.5 and "target_by_group" not in y
    assert column_type(pd.Series([None, None])) == "empty"


# --- metrics -------------------------------------------------------------------------------

def test_report_matches_independent_computation():
    rng = np.random.default_rng(0)
    p = rng.random(3000)
    y = (rng.random(3000) < p).astype(int)
    r = classification_report(p, y, np.column_stack([p, rng.normal(size=3000)]), ("p", "noise"))
    assert r["auc"] == pytest.approx(roc_auc_score(y, p))
    c = r["confusion"]
    assert c["tp"] + c["tn"] == round(r["accuracy"] * 3000)
    assert sum(c.values()) == 3000 and r["calibration_error"] < 0.05
    assert sum(b["low"] <= (b["bin_low"] + b["bin_high"]) / 2 <= b["high"]
               for b in r["reliability"]) >= 8
    # Error is highest near p = 0.5, so the informative feature must rank first.
    assert r["error_by_feature"][0]["feature"] == "p"
    one_class = classification_report(p, np.ones(3000, int))
    assert one_class["auc"] is None and "roc" not in one_class
    with pytest.raises(ValueError):
        classification_report(p, y[:-1])


def test_wilson_interval_covers():
    rng = np.random.default_rng(0)
    hits = [low <= 0.1 <= high for low, high in
            (wilson(k, 80) for k in rng.binomial(80, 0.1, 3000))]
    assert 0.93 < np.mean(hits) < 0.98
    assert wilson(0, 0) == (0.0, 1.0)


# --- monitoring ----------------------------------------------------------------------------

def test_no_alerts_when_nothing_changes():
    rng = np.random.default_rng(0)
    runs, alarms = 100, 0
    for _ in range(runs):
        a, b = rng.normal(size=(1500, 6)), rng.normal(size=(500, 6))
        r = compare_batch(a, b, [f"f{j}" for j in range(6)],
                          wrong_ref=(rng.random(1500) < 0.2).astype(float),
                          wrong_new=(rng.random(500) < 0.2).astype(float))
        alarms += bool(r["alerts"])
    assert alarms <= binom.ppf(0.999, runs, 0.02)


def test_drift_performance_and_missingness_are_reported():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(3000, 2)), rng.normal(size=(1000, 2))
    b[:, 1] += 1.0
    where = Slice((Condition(0, ">", 1.0),))
    wrong = np.where(where.mask(b), rng.random(1000) < 0.6, rng.random(1000) < 0.1).astype(float)
    r = compare_batch(a, b, ["steady", "moved"], missing_ref={"moved": 0.0},
                      missing_new={"moved": 0.3}, wrong_ref=(rng.random(3000) < 0.1).astype(float),
                      wrong_new=wrong, slices={"tail": where})
    kinds = {(x["kind"], x["subject"]) for x in r["alerts"]}
    assert ("drift", "moved") in kinds and ("drift", "steady") not in kinds
    assert ("performance", "tail") in kinds and ("missingness", "moved") in kinds
    with pytest.raises(ValueError, match="at least 30"):
        compare_batch(a, b[:10], ["a", "b"])


def test_tiny_but_significant_drift_does_not_alert():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(60_000, 1)), rng.normal(0.05, 1, size=(60_000, 1))
    r = compare_batch(a, b, ["f"])
    assert r["drift"][0]["q_value"] < 0.01 and not r["alerts"]


def test_psi_and_false_discovery_adjustment():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) == pytest.approx(0, abs=1e-9) and psi(x, x + 1) > 0.5
    np.testing.assert_allclose(benjamini_hochberg(np.array([0.01, 0.04, 0.03])),
                               [0.03, 0.04, 0.04])


# --- time series ---------------------------------------------------------------------------

def _series(n=400, seed=0):
    t = np.arange(n)
    return 100 + 0.05 * t + 10 * np.sin(2 * np.pi * t / 7) \
        + np.random.default_rng(seed).normal(0, 1, n)


@pytest.mark.parametrize("family", ["seasonal_naive", "ridge_lags", "boosted_lags"])
def test_forecasts_never_use_the_future(family):
    y = _series(200)
    cfg = ForecastConfig(family=family, horizon=7, folds=3)
    before = backtest(y, cfg)
    changed = y.copy()
    changed[-7:] += 1000  # only the last fold's targets
    after = backtest(changed, cfg)
    assert after["predicted"] == before["predicted"]
    assert before["folds"] == 3 and len(before["mae_by_horizon"]) == 7


def test_learned_forecaster_beats_naive_on_a_predictable_series():
    y = _series()
    naive, ridge = (backtest(y, ForecastConfig(family=f, folds=20))
                    for f in ("seasonal_naive", "ridge_lags"))
    assert ridge["mae"] < naive["mae"] and ridge["mase"] < 1


def test_failing_period_is_found_and_false_alarms_are_controlled():
    rng = np.random.default_rng(0)
    e = np.abs(rng.normal(0, 1, 150))
    e[60:80] += 3
    found = failing_periods(e)
    assert found and abs(found[0]["start"] - 60) <= 3 and abs(found[0]["stop"] - 80) <= 3
    runs = 60
    alarms = sum(bool(failing_periods(np.abs(rng.normal(0, 1, 100)), permutations=150, seed=k))
                 for k in range(runs))
    assert alarms <= binom.ppf(0.999, runs, 0.05)


@pytest.mark.parametrize(("y", "kw", "message"), [
    (np.arange(20.0), {}, "at least"), (np.full(300, np.nan), {}, "missing"),
    (None, {"family": "exec"}, "unknown forecaster"), (None, {"horizon": 0}, "out of range")])
def test_unusable_series_are_refused(y, kw, message):
    with pytest.raises(ValueError, match=message):
        backtest(_series() if y is None else y, ForecastConfig(**kw))
