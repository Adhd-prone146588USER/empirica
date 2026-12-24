"""Benchmark package. The investigation engine must not import from here."""

from empirica.benchmark.generator import (
    SCENARIOS,
    CaseConfig,
    Environment,
    Fault,
    Scenario,
    SealedTruth,
    make_case,
)
from empirica.benchmark.legacy import Benchmark, make_benchmark

__all__ = ["SCENARIOS", "Benchmark", "CaseConfig", "Environment", "Fault", "Scenario",
           "SealedTruth", "make_benchmark", "make_case"]
