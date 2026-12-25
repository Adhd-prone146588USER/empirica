"""The published numbers must follow from the stored evidence and the current code."""

import json
from pathlib import Path

import pytest

from empirica.benchmark.evaluate import load_study, score_policy

ROOT = Path(__file__).parents[1] / "benchmarks"


@pytest.mark.parametrize("track", ["independent", "adult", "synthetic", "few_labels"])
def test_engine_still_reaches_the_published_verdicts(track):
    published = json.loads((ROOT / "results" / f"{track}.json").read_text())["graded"]
    now = score_policy(load_study(ROOT / "studies" / track))
    assert [(g.scenario, g.seed, g.verdict, g.leading, g.grade) for g in now] \
        == [(g["scenario"], g["seed"], g["verdict"], g["leading"], g["grade"]) for g in published]


def test_warning_shown_to_users_matches_the_evidence():
    def named(*tracks):
        rows = [g for t in tracks for g in json.loads(
            (ROOT / "results" / f"{t}.json").read_text())["graded"]
            if g["family"] != "blind_spot" and g["verdict"] == "supported"]
        return sum(g["grade"] in ("wrong", "overclaim") for g in rows), len(rows)

    real, generated = named("adult"), named("independent", "synthetic")
    for file in ("src/empirica_server/report.py", "web/src/features/investigations/verdict.tsx"):
        text = " ".join((ROOT.parent / file).read_text().replace('"', " ").split())
        assert f"{real[0]} of {real[1]} named causes" in text
        assert f"{generated[0]} of {generated[1]}" in text
