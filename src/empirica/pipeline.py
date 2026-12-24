"""End-to-end first benchmark run."""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from empirica.benchmark import make_benchmark
from empirica.discovery import discover_error_slices


def run_benchmark(rows: int = 12_000, seed: int = 7, output: str | None = None) -> dict:
    benchmark = make_benchmark(rows=rows, seed=seed)
    feature_cols = [c for c in benchmark.train.columns if c not in {"target", "row_id"}]
    model = RandomForestClassifier(
        n_estimators=250, min_samples_leaf=4, class_weight="balanced_subsample",
        random_state=seed, n_jobs=-1,
    )
    model.fit(benchmark.train[feature_cols], benchmark.train["target"])

    eval_frame = benchmark.investigation
    predictions = model.predict(eval_frame[feature_cols])
    slices = discover_error_slices(eval_frame, predictions)
    report = {
        "project": "EMPIRICA",
        "version": "0.1.0",
        "seed": seed,
        "rows": rows,
        "baseline": {
            "accuracy": float(accuracy_score(eval_frame["target"], predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(eval_frame["target"], predictions)),
            "investigation_rows": len(eval_frame),
        },
        "top_slices": slices.head(100).to_dict(orient="records"),
    }
    if output:
        Path(output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
