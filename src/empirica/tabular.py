"""From untrusted CSV files to the numeric matrices the engine works on."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from empirica.types import FloatArray, IntArray

LARGEST = 1e100


class DataError(ValueError):
    """A problem with user data. The message is safe to show to the user."""


@dataclass(frozen=True)
class Limits:
    max_rows: int = 200_000
    max_columns: int = 200
    max_name_length: int = 128


def read_table(path: Path, limits: Limits | None = None) -> pd.DataFrame:
    """Parse a CSV file strictly: header required, unique names, bounded size."""
    limits = limits or Limits()
    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = (row for row in csv.reader(f) if row)
            header, first = [c.strip() for c in next(rows, [])], next(rows, [])
        if len(first) > len(header):
            # pandas would silently take the first column as row labels and shift the others.
            raise DataError("rows have more fields than the header has columns")
        if len(set(header)) < len(header) and all(header):
            raise DataError("column names must be unique")
        frame = pd.read_csv(path, nrows=limits.max_rows + 1, encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DataError("the file is not valid UTF-8 text") from exc
    except DataError:
        raise
    except (csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise DataError(f"the file could not be read as CSV: {str(exc)[:200]}") from exc
    if len(frame) > limits.max_rows:
        raise DataError(f"the file has more than {limits.max_rows:,} rows")
    if frame.empty:
        raise DataError("the file has a header but no rows")
    if frame.shape[1] > limits.max_columns:
        raise DataError(f"the file has more than {limits.max_columns} columns")
    frame.columns = [str(c).strip() for c in frame.columns]
    if any(not c or c.startswith("Unnamed:") for c in frame.columns):
        raise DataError("every column needs a name in the header row")
    if any(len(c) > limits.max_name_length for c in frame.columns):
        raise DataError(f"column names are limited to {limits.max_name_length} characters")
    if frame.columns.duplicated().any():
        raise DataError("column names must be unique")
    for name in frame.select_dtypes("number"):
        if (frame[name].abs() > LARGEST).any():
            raise DataError(f"column {name!r} holds infinite or absurdly large numbers")
    return frame


def column_type(s: pd.Series) -> str:
    """One of numeric, boolean, categorical, text or empty."""
    values = s.dropna()
    if values.empty:
        return "empty"
    distinct = values.nunique()
    if pd.api.types.is_bool_dtype(values) or (
            pd.api.types.is_numeric_dtype(values) and set(values.unique()) <= {0, 1}):
        return "boolean"
    if pd.api.types.is_numeric_dtype(values):
        return "numeric"
    return "categorical" if distinct <= max(50, 0.05 * len(values)) and distinct < len(values) \
        else "text"


def _finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def profile(frame: pd.DataFrame, target: str | None = None) -> dict[str, Any]:
    """Schema, distributions, missingness and, given a binary target, its rate by subgroup."""
    y: FloatArray | None = None
    if target is not None:
        if target not in frame:
            raise DataError(f"target column {target!r} is not in the file")
        # A batch in which only one outcome occurred is still a valid batch.
        if frame[target].nunique() != 1 or frame[target].isna().any():
            y = binary_target(frame[target])[0].astype(float)
    columns = []
    for name in frame.columns:
        s = frame[name]
        kind = column_type(s)
        info: dict[str, Any] = {"name": name, "type": kind, "missing": int(s.isna().sum()),
                                "missing_rate": float(s.isna().mean()),
                                "distinct": int(s.nunique())}
        if kind == "numeric":
            v = s.dropna().to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            counts, edges = np.histogram(v, bins=24)
            q = np.quantile(v, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
            info |= {"mean": _finite(v.mean()), "std": _finite(v.std()),
                     "quantiles": q.tolist(),
                     "histogram": {"edges": edges.tolist(), "counts": counts.tolist()}}
        elif kind in ("categorical", "boolean"):
            top = s.astype("string").value_counts().head(12)
            info["top"] = [{"value": str(k)[:80], "count": int(c)} for k, c in top.items()]
        if y is not None and name != target and kind in ("numeric", "categorical", "boolean"):
            info["target_by_group"] = _rate_by_group(s, kind, y)
        columns.append(info)
    return {"rows": len(frame), "columns": columns, "target": target,
            "duplicate_rows": int(frame.duplicated().sum()),
            "target_rate": float(y.mean()) if y is not None else None}


def _rate_by_group(s: pd.Series, kind: str, y: FloatArray) -> list[dict[str, Any]]:
    if kind == "numeric":
        groups = pd.qcut(s, 8, duplicates="drop").astype("string")
        order = list(dict.fromkeys(
            str(c) for c in pd.qcut(s, 8, duplicates="drop").cat.categories))
    else:
        groups = s.astype("string").str.slice(0, 80)
        order = [str(v) for v in groups.value_counts().head(12).index]
    out = []
    for label in order:
        m = (groups == label).fillna(False).to_numpy(dtype=bool)
        n = int(m.sum())
        if n:
            rate = float(y[m].mean())
            half = 1.96 * float(np.sqrt(max(rate * (1 - rate), 1e-9) / n))
            out.append({"group": label, "n": n, "rate": rate, "low": max(rate - half, 0.0),
                        "high": min(rate + half, 1.0)})
    return out


def binary_target(s: pd.Series, positive: str | None = None,
                  classes: Sequence[str] | None = None) -> tuple[IntArray, str]:
    """Map a two-valued column to 0/1. Returns the labels and the positive value.

    With ``classes`` already known from training, a sample may contain only one of them.
    """
    if s.isna().any():
        raise DataError(f"target column {s.name!r} has missing values")
    values = sorted({_label(v) for v in s.unique()})
    if classes is not None:
        unknown = sorted(set(values) - set(classes))
        if unknown or len(classes) != 2:
            raise DataError(f"target column {s.name!r} has values the model does not know: "
                            + ", ".join(repr(v[:40]) for v in unknown[:3]))
        values = sorted(classes)
    if len(values) != 2:
        raise DataError(f"target column {s.name!r} must have exactly 2 values; "
                        f"it has {len(values)}")
    chosen = positive if positive is not None else values[1]
    if chosen not in values:
        raise DataError(f"positive class {chosen!r} does not appear in {s.name!r}")
    return s.map(_label).eq(chosen).to_numpy().astype(np.int64), chosen


def _label(value: Any) -> str:
    """Stable text form, so 1, 1.0 and True agree across files."""
    if isinstance(value, bool | np.bool_):
        return str(int(value))
    if isinstance(value, float | np.floating) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()


@dataclass(frozen=True)
class EncodedColumn:
    """One output column of the encoder."""

    name: str
    source: str
    kind: str  # numeric, level, frequency or missing
    level: str | None = None
    fill: float = 0.0
    table: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class Encoder:
    """Turns raw frames into numeric matrices. Fitted on training data only.

    Numeric columns are median-filled, with an extra indicator column if training data had gaps.
    Categories with up to ``MAX_LEVELS`` levels become indicators; larger ones become their
    training frequency. Free text is ignored.
    """

    columns: tuple[EncodedColumn, ...]

    MAX_LEVELS = 12

    @classmethod
    def fit(cls, frame: pd.DataFrame, features: Sequence[str]) -> Encoder:
        out: list[EncodedColumn] = []
        for name in features:
            if name not in frame:
                raise DataError(f"feature {name!r} is not in the training data")
            s = frame[name]
            kind = column_type(s)
            if kind in ("text", "empty"):
                continue
            if kind == "numeric" or (kind == "boolean" and pd.api.types.is_numeric_dtype(s)):
                v = pd.to_numeric(s).astype(float)
                out.append(EncodedColumn(name, name, "numeric", fill=float(v.median())))
                if s.isna().any():
                    out.append(EncodedColumn(f"{name} is missing", name, "missing"))
                continue
            text = s.map(_label, na_action="ignore")
            counts = text.value_counts(normalize=True)
            if len(counts) <= cls.MAX_LEVELS:
                out += [EncodedColumn(f"{name}={v}", name, "level", level=str(v))
                        for v in sorted(counts.index)]
            else:
                table = tuple((str(k), float(c)) for k, c in counts.items())
                out.append(EncodedColumn(f"{name} (frequency)", name, "frequency", table=table))
        if not out:
            raise DataError("no usable feature columns: all are empty or free text")
        return cls(tuple(out))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    def transform(self, frame: pd.DataFrame) -> FloatArray:
        out = np.empty((len(frame), len(self.columns)))
        for j, c in enumerate(self.columns):
            if c.source not in frame:
                raise DataError(f"column {c.source!r} is missing from this dataset")
            s = frame[c.source]
            if c.kind == "numeric":
                v = pd.to_numeric(s, errors="coerce").astype(float)
                if v.isna().sum() > s.isna().sum():
                    raise DataError(f"column {c.source!r} should be numeric but contains text")
                values = v.replace([np.inf, -np.inf], np.nan).fillna(c.fill)
            elif c.kind == "missing":
                values = s.isna().astype(float)
            elif c.kind == "level":
                values = s.map(_label, na_action="ignore").eq(c.level).astype(float)
            else:
                values = s.map(_label, na_action="ignore").map(dict(c.table)).astype(
                    float).fillna(0.0)
            out[:, j] = values.to_numpy(dtype=float)
        return out

    def to_dict(self) -> list[dict[str, Any]]:
        return [{"name": c.name, "source": c.source, "kind": c.kind} for c in self.columns]
