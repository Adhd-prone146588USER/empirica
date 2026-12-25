"""Computation behind every background job.

These functions run in a separate, resource-limited process (see ``sandbox``). They see only a
directory of input files and JSON parameters: no database, no network client and no credentials.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from empirica.discovery import discover
from empirica.experiments import (
    EXPERIMENTS,
    MeasurementRejected,
    MeasurementRequired,
    Workbench,
    to_scale,
)
from empirica.hypotheses import HYPOTHESES, Mechanism, parts_of
from empirica.investigation import (
    REASONS,
    Checkpoint,
    EngineConfig,
    Investigation,
    claim,
    run_investigation,
)
from empirica.learner import Learner, fit, learner_from_dict, proba
from empirica.metrics import classification_report
from empirica.monitoring import MonitorConfig, compare_batch, wrong_predictions
from empirica.planner import Verdict
from empirica.repair import (
    REPAIRS,
    UPSTREAM_ADVICE,
    Predictor,
    RepairContext,
    VerifierConfig,
    baseline,
    estimate_repairs,
    relevant_repairs,
    verify_repair,
)
from empirica.tabular import (
    DataError,
    Encoder,
    Limits,
    _label,
    binary_target,
    profile,
    read_table,
)
from empirica.timeseries import ForecastConfig, backtest
from empirica.types import FloatArray, IntArray, SiteData, Slice

Emit = Callable[[str, dict[str, Any]], None]
Params = dict[str, Any]
MISSING = "MISSING"  # what a person writes for a value the source does not have
SPLIT = {"search": 0.30, "experiment": 0.40, "verify": 0.30}


def _unused(name: str, taken: set[str]) -> str:
    while name in taken:
        name = f"empirica_{name}"
    return name


def _read_answer(path: Path, limits: Limits) -> pd.DataFrame:
    """A filled-in template, with the spreadsheet guard removed."""
    return read_table(path, limits).map(_undo_defuse).rename(columns=_undo_defuse)


class Inputs:
    """Lazily loaded data for a recipe model, shared by several tasks."""

    def __init__(self, directory: Path, spec: Params, limits: Limits) -> None:
        self.directory, self.spec, self.limits = directory, spec, limits

    @cached_property
    def training(self) -> pd.DataFrame:
        return read_table(self.directory / "training.csv", self.limits)

    @cached_property
    def encoder(self) -> Encoder:
        return Encoder.fit(self.training, self.spec["features"])

    @cached_property
    def learner(self) -> Learner:
        return learner_from_dict(self.spec["learner"])

    def labels(self, frame: pd.DataFrame) -> IntArray:
        if self.spec["target"] not in frame:
            raise DataError(f"target column {self.spec['target']!r} is missing")
        return binary_target(frame[self.spec["target"]], self.spec["positive"],
                             self.spec.get("classes"))[0]

    @cached_property
    def train(self) -> tuple[FloatArray, IntArray]:
        return self.encoder.transform(self.training), self.labels(self.training)

    @cached_property
    def deployment(self) -> pd.DataFrame:
        return read_table(self.directory / "deployment.csv", self.limits)

    @cached_property
    def splits(self) -> dict[str, IntArray]:
        """Fixed random partition of deployment rows into search, experiment and verification."""
        n = len(self.deployment)
        if n < 300:
            raise DataError(f"deployment data has {n} rows; an investigation needs at least 300")
        order = np.random.default_rng(20_240_501).permutation(n)
        a, b = int(n * SPLIT["search"]), int(n * (SPLIT["search"] + SPLIT["experiment"]))
        return {"search": order[:a], "experiment": order[a:b], "verify": order[b:]}

    def deploy(self, part: str) -> tuple[FloatArray, IntArray]:
        rows = self.splits[part]
        frame = self.deployment.iloc[rows]
        return self.encoder.transform(frame), self.labels(frame)

    @cached_property
    def row_key(self) -> str:
        """Name of the row number column in templates; never the name of a user's column."""
        return _unused("row_id", {*self.training.columns, *self.deployment.columns})

    @cached_property
    def recorded(self) -> str:
        """Prefix for the recorded values shown in a re-measurement template."""
        names, prefix = set(self.deployment.columns), "recorded "
        while any(prefix + str(f) in names for f in self.spec["features"]):
            prefix = "as " + prefix
        return prefix

    @cached_property
    def site_data(self) -> SiteData:
        return SiteData(*self.train, *self.deploy("experiment"))


class UploadedSite:
    """User data as a site. Measurements come from uploaded answers or are requested."""

    def __init__(self, inputs: Inputs, answers: set[str]) -> None:
        self.inputs, self.answers, self.data = inputs, answers, inputs.site_data

    def _answer(self, experiment: str, rows: IntArray, count: int) -> pd.DataFrame:
        if experiment not in self.answers:
            raise MeasurementRequired(experiment, tuple(int(r) for r in rows), count)
        try:
            frame = _read_answer(self.inputs.directory / f"answer_{experiment}.csv",
                                 self.inputs.limits)
        except DataError as exc:
            raise MeasurementRejected(experiment, str(exc)) from exc
        if experiment == "acquire_train":
            if len(frame) < count:
                raise MeasurementRejected(
                    experiment, f"{count} new rows are needed; the file has {len(frame)}")
            return frame.iloc[:count]
        key = self.inputs.row_key
        if key not in frame:
            raise MeasurementRejected(experiment, f"the file needs a {key} column")
        if frame[key].duplicated().any():
            raise MeasurementRejected(experiment, f"{key} values must be unique")
        missing = set(rows.tolist()) - set(frame[key].tolist())
        if missing:
            raise MeasurementRejected(
                experiment, f"{len(missing)} requested rows are missing, e.g. {min(missing)}")
        return frame.set_index(key).loc[rows]

    def audit_training_labels(self, rows: IntArray) -> IntArray:
        frame = self._answer("audit_labels", rows, len(rows))
        target = self.inputs.spec["target"]
        if target not in frame:
            raise MeasurementRejected("audit_labels", f"the file needs a {target!r} column")
        known = self.inputs.training[target]
        try:
            both = pd.concat([known, frame[target]], ignore_index=True).rename(target)
            y, _ = binary_target(both, self.inputs.spec["positive"])
        except DataError as exc:
            raise MeasurementRejected("audit_labels", str(exc)) from exc
        return y[len(known):]

    def remeasure_deployment(self, rows: IntArray) -> FloatArray:
        frame = self._answer("remeasure", rows, len(rows))
        self._check_filled(frame, rows)
        try:
            return self.inputs.encoder.transform(frame)
        except DataError as exc:
            raise MeasurementRejected("remeasure", str(exc)) from exc

    def _check_filled(self, frame: pd.DataFrame, rows: IntArray) -> None:
        """An empty cell means "not filled in". Read as a value it would look like corruption."""
        inputs = self.inputs
        recorded = inputs.deployment.iloc[inputs.splits["experiment"][rows]]
        for f in inputs.spec["features"]:
            if f not in frame:
                raise MeasurementRejected("remeasure", f"the file needs a {f!r} column")
            truly_missing = frame[f].map(lambda v: isinstance(v, str) and v.strip() == MISSING)
            blank = frame[f].isna().to_numpy() & recorded[f].notna().to_numpy()
            if blank.any():
                raise MeasurementRejected(
                    "remeasure", f"{int(blank.sum())} cells of {f!r} are empty. Fill in every "
                    f"cell, and write {MISSING} where the source really has no value")
            if truly_missing.any():
                values = frame[f].mask(truly_missing)
                numeric = pd.api.types.is_numeric_dtype(inputs.training[f])
                frame[f] = pd.to_numeric(values, errors="coerce") if numeric else values

    def acquire_training(self, where: Slice, n: int) -> tuple[FloatArray, IntArray]:
        frame = self._answer("acquire_train", np.empty(0, dtype=np.int64), n)
        try:
            x, y = self.inputs.encoder.transform(frame), self.inputs.labels(frame)
        except DataError as exc:
            raise MeasurementRejected("acquire_train", str(exc)) from exc
        outside = int((~where.mask(x)).sum())
        if outside > 0.1 * n:
            raise MeasurementRejected(
                "acquire_train", f"{outside} of {n} new rows fall outside the slice")
        return x, y


def _limits(params: Params) -> Limits:
    return Limits(**params["limits"])


def profile_dataset(directory: Path, params: Params, emit: Emit, out: Path) -> Params:
    frame = read_table(directory / "data.csv", _limits(params))
    if params["kind"] == "timeseries":
        _series(frame, params["time_column"], params["value_column"])
    return {"profile": profile(frame, params.get("target"))}


def _series(frame: pd.DataFrame, time: str, value: str) -> tuple[pd.Series, FloatArray]:
    for name in (time, value):
        if name not in frame:
            raise DataError(f"column {name!r} is not in the file")
    stamps = pd.to_datetime(frame[time], errors="coerce", format="ISO8601")
    if stamps.isna().any():
        raise DataError(f"column {time!r} must contain ISO 8601 dates")
    if stamps.duplicated().any():
        raise DataError(f"column {time!r} has repeated times; one row per period is needed")
    numbers = pd.to_numeric(frame[value], errors="coerce")
    if numbers.isna().any():
        raise DataError(f"column {value!r} must be numeric with no gaps")
    order = np.argsort(stamps.to_numpy())
    steps = np.diff(stamps.to_numpy()[order]).astype("timedelta64[s]").astype(float)
    # Calendar months differ in length, so allow a little slack before calling it irregular.
    if len(steps) and steps.max() > 1.2 * np.median(steps):
        raise DataError("the series has gaps; fill missing periods first")
    return stamps.iloc[order], numbers.to_numpy(dtype=float)[order]


def _importance(model: Any, x: FloatArray, y: IntArray, names: tuple[str, ...]
                ) -> list[dict[str, Any]]:
    """Rise in log loss when a feature is shuffled."""
    rng = np.random.default_rng(0)

    def loss(z: FloatArray) -> float:
        p = np.clip(proba(model, z), 1e-6, 1 - 1e-6)
        return float(-np.mean(np.where(y == 1, np.log(p), np.log1p(-p))))

    base, out = loss(x), []
    for j, name in enumerate(names):
        z = x.copy()
        z[:, j] = rng.permutation(z[:, j])
        out.append({"feature": name, "importance": loss(z) - base})
    return sorted(out, key=lambda d: -float(d["importance"]))


def train_model(directory: Path, params: Params, emit: Emit, out: Path) -> Params:
    """Validate a recipe and report out-of-fold performance on its own training data."""
    spec, limits = params["spec"], _limits(params)
    if params["kind"] == "forecast":
        frame = read_table(directory / "training.csv", limits)
        stamps, values = _series(frame, spec["time_column"], spec["value_column"])
        result = backtest(values, ForecastConfig(**spec["forecaster"]))
        result["time"] = [t.isoformat() for t in stamps.iloc[result["index"]]]
        for period in result["failing_periods"]:
            period["from"], period["to"] = (result["time"][period["start"]],
                                            result["time"][period["stop"] - 1])
        return {"metrics": result, "spec": spec}
    raw = read_table(directory / "training.csv", limits)
    if spec["target"] not in raw:
        raise DataError(f"target column {spec['target']!r} is not in the training data")
    if len(raw) < 200:
        raise DataError("training data needs at least 200 rows")
    _, positive = binary_target(raw[spec["target"]], spec.get("positive"))
    features = spec.get("features") or [c for c in raw.columns if c != spec["target"]]
    if spec["target"] in features:
        raise DataError("the target cannot also be a feature")
    classes = sorted({_label(v) for v in raw[spec["target"]].unique()})
    spec = {**spec, "positive": positive, "classes": classes, "features": features}
    inputs = Inputs(directory, spec, limits)
    x, y = inputs.train
    fold = np.random.default_rng(0).integers(0, 3, len(y))
    p = np.empty(len(y))
    for k in range(3):
        emit("progress", {"stage": "cross-validating", "done": k, "total": 3})
        p[fold == k] = proba(fit(inputs.learner, x[fold != k], y[fold != k]), x[fold == k])
    report = classification_report(p, y, x, inputs.encoder.names)
    model = fit(inputs.learner, x[fold != 0], y[fold != 0])
    report["importance"] = _importance(model, x[fold == 0], y[fold == 0], inputs.encoder.names)
    report["encoded_features"] = inputs.encoder.to_dict()
    report["source"] = "three-fold cross-validation on training data"
    return {"metrics": report, "spec": spec}


def _acquired(directory: Path, inputs: Inputs) -> tuple[FloatArray, IntArray] | None:
    path = directory / "answer_acquire_train.csv"
    if not path.exists():
        return None
    frame = _read_answer(path, inputs.limits).iloc[:Workbench.ACQUIRE_ROWS]
    return inputs.encoder.transform(frame), inputs.labels(frame)


def _predictor(directory: Path, params: Params) -> tuple[Inputs, Predictor]:
    """Rebuild a model from its specification. Training is deterministic and quick."""
    spec = params["spec"]
    base = spec.get("base", spec)
    inputs = Inputs(directory, base, _limits(params))
    if "repair" not in spec:
        x, y = inputs.train
        return inputs, Predictor(fit(inputs.learner, x, y), tuple(range(x.shape[1])))
    ctx = RepairContext(inputs.site_data, Slice.from_list(spec["slice"]), inputs.learner,
                        spec["suspect_feature"], _acquired(directory, inputs))
    return inputs, REPAIRS[spec["repair"]].build(ctx)


def evaluate_model(directory: Path, params: Params, emit: Emit, out: Path) -> Params:
    frame = read_table(directory / "data.csv", _limits(params))
    if params["kind"] == "predictions":
        p, y, x, names = _external(frame, params["spec"])
        return {"result": classification_report(p, y, x, names)}
    inputs, model = _predictor(directory, params)
    x = inputs.encoder.transform(frame)
    result = classification_report(model.proba(x), inputs.labels(frame), x, inputs.encoder.names)
    if params["in_sample"]:
        result["source"] = "data the model was fitted on, so the error is too low"
    return {"result": result}


def _external(frame: pd.DataFrame, spec: Params
              ) -> tuple[FloatArray, IntArray, FloatArray, tuple[str, ...]]:
    """Predictions made elsewhere, with whatever metadata columns came along."""
    column, target = spec["probability_column"], spec["target"]
    for name in (column, target):
        if name not in frame:
            raise DataError(f"column {name!r} is not in this dataset")
    p = pd.to_numeric(frame[column], errors="coerce")
    if p.isna().any() or (p < 0).any() or (p > 1).any():
        raise DataError(f"column {column!r} must hold probabilities between 0 and 1")
    positive = spec.get("positive")
    # Without a training set the classes are only known when they are plain 0 and 1.
    plain = {_label(v) for v in frame[target].unique()} <= {"0", "1"} and positive in (None, "1")
    y, _ = binary_target(frame[target], "1" if plain else positive, ("0", "1") if plain else None)
    encoder = Encoder.fit(frame, [c for c in frame.columns if c not in (column, target)])
    return p.to_numpy(dtype=float), y, encoder.transform(frame), encoder.names


def discover_slices(directory: Path, params: Params, emit: Emit, out: Path) -> Params:
    """Find failing slices. Works for recipe models and for external predictions."""
    if params["kind"] == "predictions":
        frame = read_table(directory / "deployment.csv", _limits(params))
        p, y, x, names = _external(frame, params["spec"])
        wrong = wrong_predictions(p, y)
        half = np.random.default_rng(20_240_501).permutation(len(y))
        a, b = half[:len(y) // 2], half[len(y) // 2:]
        findings = discover(x[a], wrong[a], x[b], wrong[b])
        rates = float(wrong[b].mean())
    else:
        inputs, model = _predictor(directory, params)
        names = inputs.encoder.names
        (xs, ys), (xe, ye) = inputs.deploy("search"), inputs.deploy("experiment")
        es, ee = (wrong_predictions(model.proba(x), y) for x, y in ((xs, ys), (xe, ye)))
        findings = discover(xs, es, xe, ee)
        rates = float(ee.mean())
    return {"discovery": {
        "overall_error": rates,
        "findings": [{
            "conditions": f.where.to_list(), "description": f.where.describe(names),
            "search_lift": f.search_lift, "lift": f.confirm_lift, "lift_low": f.confirm_lift_low,
            "error": f.confirm_error, "n": f.confirm_n, "p_value": f.p_value,
            "p_adjusted": f.p_adjusted, "confirmed": f.confirmed} for f in findings]}}


def _describe(inv: Investigation, names: tuple[str, ...], budget: float) -> Params:
    """Everything the interface needs to explain a conclusion."""
    c = inv.conclusion
    model = inv.model
    assert model is not None
    observed = {**inv.observations, **{s.experiment: s.outcome for s in c.steps}}
    landscape = []
    for name in (*inv.observations, *EXPERIMENTS):
        j = model.index[name]
        sd = np.sqrt(model.scale[:-1, j, j] * model.config.dof / (model.config.dof - 2))
        landscape.append({
            "experiment": name, "observed": observed.get(name),
            "cost": EXPERIMENTS[name].cost if name in EXPERIMENTS else 0.0,
            "predictions": [{"cause": str(m), "mean": float(model.mean[h, j]), "sd": float(sd[h])}
                            for h, m in enumerate(model.mechanisms[:-1])]})
    parts = sorted(parts_of(c.leading)) if c.verdict is Verdict.SUPPORTED else []
    return {
        "verdict": str(c.verdict), "reason": REASONS[c.verdict], "leading": str(c.leading),
        "supported": c.verdict is Verdict.SUPPORTED,
        "claim": claim(c.leading) if c.verdict is Verdict.SUPPORTED else None,
        "advice": [UPSTREAM_ADVICE[m] for m in parts if m in UPSTREAM_ADVICE],
        "causes": sorted((
            {"cause": str(m), "probability": p, "claim": claim(m),
             "fits": c.adequacy.get(m, 1.0), "credible": m in c.credible_set,
             "rejected": m in c.rejected,
             "predictions": {k: str(v) for k, v in HYPOTHESES[m].predictions.items()}
             if isinstance(m, Mechanism) and m in HYPOTHESES else {}}
            for m, p in c.posterior.items()), key=lambda d: -float(str(d["probability"]))),
        "missing_tests": [{"rival": str(m), "experiments": list(t)}
                          for m, t in c.missing_tests.items()],
        "withheld_bits": c.withheld_bits, "remaining_bits": c.remaining_bits,
        "spent": c.spent, "budget": budget, "stages": inv.stages, "landscape": landscape,
        "observations": inv.observations, "suspect_feature": inv.suspect_feature,
        "suspect_feature_name": names[inv.suspect_feature],
        "engine_id": inv.investigation_id, "ledger_head": inv.ledger.head,
        "relevant_repairs": list(relevant_repairs(c))}


def _template(site: UploadedSite, request: MeasurementRequired, where: Slice, out: Path
              ) -> tuple[str, list[int]]:
    """CSV for whoever supplies the measurements. Recorded labels are hidden from annotators.

    Also returns the position of each row in the uploaded file, so a person can find the record.
    """
    inputs = site.inputs
    target, features = inputs.spec["target"], inputs.spec["features"]
    if request.experiment == "audit_labels":
        source = np.array(request.rows)
        frame = inputs.training.iloc[source].drop(columns=[target]).copy()
        frame.insert(0, inputs.row_key, list(request.rows))
        frame[target] = ""
    elif request.experiment == "remeasure":
        source = inputs.splits["experiment"][list(request.rows)]
        raw = inputs.deployment.iloc[source]
        frame = raw[features].rename(columns={f: inputs.recorded + f for f in features})
        frame.insert(0, inputs.row_key, list(request.rows))
        for f in features:
            frame[f] = ""
    else:
        inside = where.mask(inputs.train[0])
        frame, source = inputs.training[inside].head(3), np.empty(0, dtype=np.int64)
    path = out / "template.csv"
    # A leading apostrophe stops spreadsheets from running formula-like text.
    frame.map(_defuse).rename(columns=_defuse).to_csv(path, index=False)
    return path.name, [int(r) for r in source]


FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


def _defuse(value: Any) -> Any:
    return f"'{value}" if isinstance(value, str) and value.startswith(FORMULA_STARTS) else value


def _undo_defuse(value: Any) -> Any:
    """Inverse of :func:`_defuse`, so that a filled-in template returns the original values."""
    guarded = isinstance(value, str) and value[:1] == "'" and value[1:].startswith(FORMULA_STARTS)
    return value[1:] if guarded else value


def investigate(directory: Path, params: Params, emit: Emit, out: Path) -> Params:
    spec = params["spec"]
    inputs = Inputs(directory, spec, _limits(params))
    where = Slice.from_list(params["slice"])
    site = UploadedSite(inputs, set(params["answers"]))
    prior = params.get("prior")
    config = EngineConfig(seed=params["seed"], learner=inputs.learner, worlds=params["twins"],
                          candidates=params["candidates"],
                          prior=tuple(prior) if prior else None)
    config = replace(config, planner=replace(config.planner, budget=params["budget"]))
    saved = directory / "checkpoint.npz"
    state = Checkpoint.loads(saved.read_bytes()) if saved.exists() else Checkpoint()

    def save(current: Checkpoint) -> None:
        temporary = out / "checkpoint.tmp"
        temporary.write_bytes(current.dumps())
        temporary.replace(out / "checkpoint.npz")

    try:
        inv = run_investigation(
            site, where, config, withheld=tuple(params["unavailable"]), checkpoint=state,
            workers=params["workers"], save=save,
            progress=lambda stage, done, total: emit(
                "progress", {"stage": stage, "done": done, "total": total}))
    except MeasurementRequired as request:
        template, source = _template(site, request, where, out)
        return {"measurement": {
            "experiment": request.experiment, "count": request.count, "template": template,
            "rows": [{"row_id": r, "file_row": s}
                     for r, s in zip(request.rows, source, strict=False)]}}
    records = [{**r.stable(), "seconds": r.seconds,
                "scaled_outcome": None if r.outcome is None else to_scale(r.experiment, r.outcome)}
               for r in inv.ledger.records]
    return {"conclusion": _describe(inv, inputs.encoder.names, params["budget"]),
            "experiments": records}


def _repair_context(directory: Path, params: Params) -> tuple[Inputs, RepairContext]:
    inputs = Inputs(directory, params["spec"], _limits(params))
    return inputs, RepairContext(inputs.site_data, Slice.from_list(params["slice"]),
                                 inputs.learner, params["suspect_feature"],
                                 _acquired(directory, inputs))


def rank_repairs(directory: Path, params: Params, emit: Emit, out: Path) -> Params:
    _, ctx = _repair_context(directory, params)
    relevant = set(params["relevant"])
    return {"result": {"candidates": [
        {**asdict(e), "score": e.score, "relevant": e.repair in relevant,
         "category": REPAIRS[e.repair].category, "description": REPAIRS[e.repair].description}
        for e in estimate_repairs(ctx)]}}


def verify(directory: Path, params: Params, emit: Emit, out: Path) -> Params:
    inputs, ctx = _repair_context(directory, params)
    x, y = inputs.deploy("verify")
    before, after = baseline(ctx), REPAIRS[params["repair"]].build(ctx)
    report = verify_repair(params["repair"], before, after, x, y, ctx.where,
                           VerifierConfig(alpha=params["alpha"]))
    result = {**asdict(report), "decision": str(report.decision), "alpha": params["alpha"],
              "category": REPAIRS[params["repair"]].category,
              "description": REPAIRS[params["repair"]].description}
    names = inputs.encoder.names
    for group in (result["target"], *result["groups"]):
        group["label"] = _group_label(group["group"], names)
    result["before"] = classification_report(before.proba(x), y)
    result["after"] = classification_report(after.proba(x), y)
    return {"result": result}


def _group_label(group: str, names: tuple[str, ...]) -> str:
    fixed = {"overall": "All rows", "outside_slice": "Outside the slice",
             "target_slice": "Failing slice"}
    if group in fixed:
        return fixed[group]
    column, side = group[1:].split("_")
    return f"{names[int(column)]}, {'lower' if side == 'low' else 'upper'} half"


def monitor_batch(directory: Path, params: Params, emit: Emit, out: Path) -> Params:
    limits = _limits(params)
    reference = read_table(directory / "reference.csv", limits)
    batch = read_table(directory / "data.csv", limits)
    spec, target = params["spec"], (params["spec"].get("base") or params["spec"])["target"]
    labelled = target in batch and target in reference
    wrong_ref = wrong_new = None
    if params["kind"] == "predictions":
        column = spec["probability_column"]
        features = [c for c in reference.columns if c not in (column, target)]
        encoder = Encoder.fit(reference, features)
        if labelled:
            wrong_ref, wrong_new = (wrong_predictions(*_external(f, spec)[:2])
                                    for f in (reference, batch))
    else:
        inputs, model = _predictor(directory, params)
        encoder = inputs.encoder
        if labelled:
            wrong_ref, wrong_new = (wrong_predictions(model.proba(encoder.transform(f)),
                                                      inputs.labels(f))
                                    for f in (reference, batch))
    if params["held_out_only"]:
        # The repair was fitted on part of this file; only the verification rows are untouched.
        rows = inputs.splits["verify"]
        reference = reference.iloc[rows]
        wrong_ref = wrong_ref[rows] if wrong_ref is not None else None
    sources = {c.source for c in encoder.columns}
    config = MonitorConfig(**params.get("config", {}))
    result = compare_batch(
        encoder.transform(reference), encoder.transform(batch), encoder.names, config,
        missing_ref={c: float(reference[c].isna().mean()) for c in sources},
        missing_new={c: float(batch[c].isna().mean()) for c in sources},
        wrong_ref=wrong_ref, wrong_new=wrong_new,
        slices={k: Slice.from_list(v) for k, v in params.get("slices", {}).items()})
    return {"result": {**result, "labelled": labelled}}


TASKS: dict[str, Callable[[Path, Params, Emit, Path], Params]] = {
    "profile_dataset": profile_dataset, "train_model": train_model,
    "evaluate_model": evaluate_model, "discover": discover_slices, "investigate": investigate,
    "rank_repairs": rank_repairs, "verify_repair": verify, "monitor_batch": monitor_batch}
