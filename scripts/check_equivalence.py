"""How separable are the designed-equivalent fault pairs without the decisive measurement?

Uses 200 fresh seeds per fault and a classifier trained on benchmark truth. 50% is chance.
Run with: python scripts/check_equivalence.py benchmarks/results/equivalence.json  (3 minutes)
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from empirica.benchmark import SCENARIOS
from empirica.benchmark.validity import PAIRS, _accuracy, _real_outcomes
from empirica.twin import OUTCOMES


def main(output: Path) -> None:
    by_name = {s.name: s for s in SCENARIOS}
    results = []
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for a, b, decisive in PAIRS:
            jobs = [(by_name[str(a)], k) for k in range(2000, 2200)]
            jobs += [(by_name[str(b)], k) for k in range(5000, 5200)]
            rows = list(pool.map(_real_outcomes, jobs, chunksize=8))
            x = np.array([r[2] for r in rows])
            keep = [i for i, n in enumerate(OUTCOMES) if n != decisive]
            results.append({"pair": [str(a), str(b)], "withheld": decisive, "n": len(rows),
                            "accuracy_without": _accuracy(
                                x[:, keep], np.array([r[0] for r in rows]),
                                np.array([r[1] for r in rows]))})
    output.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main(Path(sys.argv[1]))
