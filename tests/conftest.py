import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

from empirica.benchmark import SCENARIOS, CaseConfig, make_case
from empirica.twin import OUTCOMES

SMALL = CaseConfig(n_train=1500, n_search=1000, n_experiment=1200, n_verify=1500, n_final=2000)
BY_NAME = {s.name: s for s in SCENARIOS}


@pytest.fixture(scope="session")
def small_case():
    def build(name, seed=3, config=SMALL):
        return make_case(BY_NAME[name], seed, config)
    return build


@pytest.fixture
def toy_simulations():
    """Seven mechanisms whose outcomes differ only along known coordinates."""
    rng = np.random.default_rng(0)
    out = rng.normal(0, 0.05, (7, 30, len(OUTCOMES)))
    out[1, :, OUTCOMES.index("audit_labels")] += 0.8
    out[2, :, OUTCOMES.index("acquire_train")] += 0.8
    out[3, :, OUTCOMES.index("remeasure")] += 0.8
    out[4, :, OUTCOMES.index("ablate_feature")] += 0.8
    out[5, :, OUTCOMES.index("refit_deploy")] += 0.8
    out[6, :, OUTCOMES.index("raise_capacity")] += 0.8
    return out
