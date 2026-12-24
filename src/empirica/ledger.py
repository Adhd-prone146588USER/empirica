"""Append-only experiment ledger with a hash chain.

Every experiment that runs is written, including failures and results that contradict the final
conclusion. Each line commits to the previous one, so deletion, reordering or editing is
detectable by :func:`verify_ledger`. (It detects tampering; it cannot prevent a full rewrite.)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from empirica.types import SiteData

GENESIS = "0" * 64


def digest(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def data_version(data: SiteData) -> str:
    h = hashlib.sha256()
    for a in (data.x_train, data.y_train, data.x_deploy, data.y_deploy):
        h.update(str((a.shape, a.dtype)).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def code_version() -> str:
    """Hash of every Python source file in the installed package."""
    root = Path(__file__).parent
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        h.update(str(path.relative_to(root)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


@dataclass(frozen=True)
class ExperimentRecord:
    experiment_id: str
    investigation_id: str
    sequence: int
    experiment: str
    hypotheses_tested: list[str]
    intervention: str
    control: str
    dataset_version: str
    learner: dict[str, float]
    seed: int
    code_version: str
    status: str
    outcome: float | None
    ci_low: float | None
    ci_high: float | None
    n: int
    detail: dict[str, float]
    expected_bits: dict[str, float]
    posterior_before: dict[str, float]
    posterior_after: dict[str, float]
    hypothesis_status: dict[str, str]
    interpretation: str
    cost: float
    model_fits: int
    seconds: float

    def stable(self) -> dict[str, Any]:
        """Everything except wall-clock time: identical across reruns."""
        d = asdict(self)
        d.pop("seconds")
        return d


class Ledger:
    """In-memory ledger that optionally mirrors to a JSONL file as it grows."""

    def __init__(self, path: Path | None = None) -> None:
        self.records: list[ExperimentRecord] = []
        self.path = path
        self._head = GENESIS
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")

    @property
    def head(self) -> str:
        return self._head

    def append(self, record: ExperimentRecord) -> None:
        body = record.stable()
        entry = digest({"previous": self._head, "record": body})
        if self.path is not None:
            line = {"previous": self._head, "hash": entry, "record": body,
                    "seconds": record.seconds}
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line, sort_keys=True) + "\n")
        self._head = entry
        self.records.append(record)


def verify_ledger(path: Path, expected_head: str | None = None) -> bool:
    """Check the chain. Pass the reported head hash to also detect truncation."""
    head = GENESIS
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry["previous"] != head:
            return False
        if digest({"previous": head, "record": entry["record"]}) != entry["hash"]:
            return False
        head = entry["hash"]
    return expected_head is None or head == expected_head
