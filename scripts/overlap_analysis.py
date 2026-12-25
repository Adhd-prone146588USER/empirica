"""Post-hoc: how do results depend on whether the investigated slice is the faulty region?

Usage: python scripts/overlap_analysis.py benchmarks/studies/adult [more studies]
"""

import sys
from pathlib import Path

from empirica.benchmark.evaluate import load_study, score_policy

for path in sys.argv[1:]:
    study = load_study(Path(path))
    rows = [(case.overlap, graded) for case, graded in
            zip(study.cases, score_policy(study), strict=True)
            if case.scenario.name != "none" and graded.family != "blind_spot"]
    for label, group in (("over half", [g for o, g in rows if o > 0.5]),
                         ("half or less", [g for o, g in rows if o <= 0.5])):
        named = [g for g in group if g.verdict == "supported"]
        false = sum(g.grade in ("wrong", "overclaim") for g in named)
        identifiable = [g for g in group if g.family == "identifiable"]
        correct = sum(g.grade == "correct" for g in identifiable)
        print(f"{path}: overlap {label}: {len(group)} cases, {len(named)} causes named, "
              f"{false} of them false; {correct} of {len(identifiable)} identifiable correct")
