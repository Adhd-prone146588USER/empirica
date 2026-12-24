"""Synthetic benchmark with evaluator-only ground truth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Benchmark:
    train: pd.DataFrame
    investigation: pd.DataFrame
    final_test: pd.DataFrame
    ground_truth: dict[str, object]


def make_benchmark(rows: int = 12_000, seed: int = 7) -> Benchmark:
    """Create a binary classification task with hidden subgroup label corruption.

    The investigator receives features and observed labels only. The true labels and
    corruption mask are kept in `ground_truth` for evaluator use and are never joined
    into the investigator-visible frames.
    """
    if rows < 1_000:
        raise ValueError("rows must be at least 1000 for stable subgroup evaluation")

    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, 6))
    columns = [f"x{i}" for i in range(x.shape[1])]
    frame = pd.DataFrame(x, columns=columns)

    # Nonlinear signal with modest noise. x0/x1 define a subgroup but are not
    # themselves a direct copy of the target.
    logits = 1.25 * x[:, 0] - 0.9 * x[:, 1] + 0.7 * x[:, 2] * x[:, 3]
    logits += 0.35 * np.sin(2.0 * x[:, 4])
    probability = 1.0 / (1.0 + np.exp(-logits))
    true_y = rng.binomial(1, probability)

    # Hidden mechanism: systematic label flips in a region of feature space.
    affected = (x[:, 0] > 0.65) & (x[:, 1] < -0.35)
    flip = affected & (rng.random(rows) < 0.48)
    observed_y = true_y.copy()
    observed_y[flip] = 1 - observed_y[flip]

    frame["target"] = observed_y
    frame["row_id"] = np.arange(rows, dtype=np.int64)

    # Split before any investigator analysis. Final test is untouched by discovery.
    train, remainder = train_test_split(
        frame, test_size=0.40, random_state=seed, stratify=observed_y
    )
    investigation, final_test = train_test_split(
        remainder, test_size=0.50, random_state=seed + 1,
        stratify=remainder["target"],
    )

    # Hidden metadata is evaluator-only; do not pass it to discovery functions.
    truth = {
        "mechanism": "conditional_label_corruption",
        "affected_rule": {"x0": "> 0.65", "x1": "< -0.35"},
        "affected_row_ids": np.flatnonzero(affected).tolist(),
        "corrupted_row_ids": np.flatnonzero(flip).tolist(),
        "seed": seed,
        "rows": rows,
    }
    return Benchmark(train, investigation, final_test, truth)
