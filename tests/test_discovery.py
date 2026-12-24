import numpy as np
from sklearn.ensemble import RandomForestClassifier

from empirica.benchmark import make_benchmark
from empirica.discovery import discover_error_slices


def test_discovery_ranks_injected_failure_region_near_top():
    benchmark = make_benchmark(rows=10_000, seed=7)
    features = [c for c in benchmark.train.columns if c not in {"target", "row_id"}]
    model = RandomForestClassifier(
        n_estimators=180, min_samples_leaf=3, random_state=7, n_jobs=-1
    ).fit(benchmark.train[features], benchmark.train["target"])
    predictions = model.predict(benchmark.investigation[features])
    results = discover_error_slices(benchmark.investigation, predictions)

    top = results.head(100)
    assert not top.empty
    assert np.isfinite(top["q_value"]).all()
    # The scanner must surface a two-feature interaction involving both dimensions
    # used by the hidden corruption mechanism, without receiving that rule.
    assert any(
        row["order"] == 2
        and {condition["feature"] for condition in row["conditions"]} == {"x0", "x1"}
        for _, row in top.iterrows()
    )
