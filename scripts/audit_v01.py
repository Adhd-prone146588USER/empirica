"""Reproduce the empirical findings in docs/AUDIT.md about the v0.1.0 code (about 1 minute).

Run with: python scripts/audit_v01.py
"""

from __future__ import annotations

import inspect
import types

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from empirica.benchmark import legacy
from empirica.legacy_discovery import discover_error_slices


def without_corruption() -> types.ModuleType:
    """The v0.1 generator with its flip probability set to zero and nothing else changed."""
    source = inspect.getsource(legacy)
    edited = source.replace("rng.random(rows) < 0.48", "rng.random(rows) < 0.0")
    if edited == source:
        raise RuntimeError("legacy generator changed; cannot remove the corruption")
    module = types.ModuleType("legacy_clean")
    __import__("sys").modules["legacy_clean"] = module
    exec(edited, module.__dict__)
    return module


def original_test_passes(result) -> bool:  # type: ignore[no-untyped-def]
    """The exact assertion made by v0.1's only discovery test."""
    return any(r["order"] == 2 and {c["feature"] for c in r["conditions"]} == {"x0", "x1"}
               for _, r in result.head(100).iterrows())


def main() -> None:
    for name, module in (("with corruption", legacy), ("corruption removed", without_corruption())):
        passed, significant, seen, fresh, support = [], [], [], [], []
        for seed in range(5):
            b = module.make_benchmark(rows=10_000, seed=seed)
            cols = [c for c in b.train if c.startswith("x")]
            model = RandomForestClassifier(100, min_samples_leaf=3, random_state=seed).fit(
                b.train[cols], b.train.target)
            r = discover_error_slices(b.investigation, model.predict(b.investigation[cols]))
            top = r.iloc[0]
            wrong = (model.predict(b.final_test[cols]) != b.final_test.target).to_numpy()
            mask = np.logical_and.reduce([
                (b.final_test[c["feature"]] > c["threshold"]) if c["operator"] == ">"
                else (b.final_test[c["feature"]] <= c["threshold"]) for c in top["conditions"]])
            passed.append(original_test_passes(r))
            significant.append(int((r.q_value < 0.05).sum()))
            seen.append(top.error_rate_lift)
            fresh.append(wrong[mask].mean() - wrong[~mask].mean())
            support.append(top.support)
        print(f"{name}: discovery test passes {sum(passed)}/5; slices with q<0.05 {significant}; "
              f"top-slice lift {np.mean(seen):.3f} in sample, {np.mean(fresh):.3f} on fresh data; "
              f"top-slice support {np.mean(support):.2f}")

    b = legacy.make_benchmark(rows=5_000, seed=1)
    rng = np.random.default_rng(0)
    alarms, lifts = 0, []
    y = b.investigation.target.to_numpy()
    for _ in range(25):
        r = discover_error_slices(b.investigation, np.where(rng.random(len(y)) < 0.25, 1 - y, y))
        alarms += int(r.q_value.min() < 0.05)
        lifts.append(r.error_rate_lift.iloc[0])
    print(f"homogeneous error: {alarms}/25 datasets with q<0.05; "
          f"mean reported top-slice lift {np.mean(lifts):.3f} (truth: 0)")


if __name__ == "__main__":
    main()
