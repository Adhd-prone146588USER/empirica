"""Markdown export of an investigation. Every number comes from stored records."""

from __future__ import annotations

from typing import Any

from empirica import __version__
from empirica_server.db import Dataset, Model, Repair
from empirica_server.schemas import InvestigationDetail

LABELS = {
    "supported": "One cause is supported",
    "unresolved_not_identifiable_with_available_experiments":
        "Unresolved: the available experiments cannot separate the remaining causes",
    "unresolved_budget_exhausted": "Unresolved: the experiment budget ran out",
    "unresolved_no_listed_cause_fits": "Unresolved: no listed cause fits the evidence"}


def words(name: str) -> str:
    return name.replace("_", " ")


def _cell(text: Any) -> str:
    """Keep user-supplied names from breaking tables or injecting markup."""
    return str(text).replace("|", "\\|").replace("\n", " ").replace("<", "&lt;")


def _dataset(d: Dataset | None) -> str:
    return f"{_cell(d.name)} v{d.version}, {d.n_rows:,} rows, SHA-256 `{d.blob}`" \
        if d and d.n_rows is not None else "no longer available"


def markdown_report(i: InvestigationDetail, model: Model | None, training: Dataset | None,
                    deployment: Dataset | None, repairs: list[Repair]) -> str:
    c = i.conclusion or {}
    finding = (i.discovery or {})["findings"][i.slice_index or 0]
    out = [f"# Investigation: {_cell(i.name)}", "",
           f"**{LABELS[c['verdict']]}.** {c['reason']}", ""]
    if c["supported"]:
        out += [f"**Cause:** {words(c['leading'])}. {c['claim']}", ""]
        out += [f"- Upstream: {a}" for a in c["advice"]]
        out += ["", "This conclusion is conditional on the listed hypotheses and on simulations "
                    "of this dataset. It is not proof.", "",
                "In tests with faults planted in real census records, 13 of 24 named causes were "
                "wrong or not justified; with generated data it was 1 of 56. Check the cause at "
                "its source before acting on it.", ""]
    else:
        names = [words(k["cause"]) for k in c["causes"] if k["credible"]]
        out += [f"**Still possible:** {', '.join(names)}.", ""]
        out += [f"- Not separated from *{words(t['rival'])}*. This would need: "
                f"{', '.join(words(e) for e in t['experiments'])}." for t in c["missing_tests"]]
        out.append("")
    out += ["## The failure", "",
            f"Slice: `{finding['description'].replace('`', '')}`", "",
            f"Error in the slice is {finding['error']:.1%} on {finding['n']} fresh rows, "
            f"{100 * finding['lift']:.1f} points above the rest "
            f"(lower 95% bound {100 * finding['lift_low']:.1f}; "
            f"adjusted p = {finding['p_adjusted']:.2g}).", "",
            "## Explanations considered", "",
            "| Cause | Probability | Status | Data plausible under this cause (p) |",
            "|---|---|---|---|"]
    for k in c["causes"]:
        status = "still credible" if k["credible"] else "unlikely"
        if k["rejected"]:
            status = "rejected"
        if c["supported"] and k["cause"] == c["leading"]:
            status = "supported"
        out.append(f"| {words(k['cause'])} | {k['probability']:.3f} | {status} "
                   f"| {k['fits']:.2f} |")
    out += ["", f"## Experiments ({c['spent']:g} of {c['budget']:g} budget units spent)", "",
            "| # | Experiment | Intervention | Outcome (95% CI) | n | Status |",
            "|---|---|---|---|---|---|"]
    for e in i.experiments:
        r = e.record
        value = "n/a" if r["outcome"] is None else \
            f"{r['outcome']:.3f} ({r['ci_low']:.3f} to {r['ci_high']:.3f})"
        out.append(f"| {e.sequence + 1} | {words(e.name)} | {r['intervention']} | {value} "
                   f"| {r['n']} | {e.status} |")
    out += ["", *(f"{e.sequence + 1}. {_cell(e.record['interpretation'])}"
                  for e in i.experiments), ""]
    verified = [r for r in repairs if r.attempt > 0 and r.status == "ready" and r.result]
    if verified:
        out += ["## Repairs verified on untouched data", "",
                "| Repair | Decision | Slice error | Overall error | Level | Reasons |",
                "|---|---|---|---|---|---|"]
        for repair in verified:
            v: dict[str, Any] = repair.result or {}
            overall = next(g for g in v["groups"] if g["group"] == "overall")
            out.append(f"| {words(repair.name)} | **{v['decision']}** "
                       f"| {v['target']['error_before']:.1%} to {v['target']['error_after']:.1%} "
                       f"| {overall['error_before']:.1%} to {overall['error_after']:.1%} "
                       f"| {v['alpha']:.4f} | {_cell('; '.join(v['reasons']))} |")
        out.append("")
    first = i.experiments[0].record if i.experiments else {}
    out += ["## Provenance", "",
            f"- EMPIRICA {__version__}, engine code `{first.get('code_version', 'n/a')}`",
            f"- Investigation `{i.id}`, engine run `{c['engine_id']}`, "
            f"seed {i.config.get('seed', 0)}",
            f"- Training data: {_dataset(training)}", f"- Deployment data: {_dataset(deployment)}",
            f"- Model: {_cell(model.name)} v{model.version}, `{model.spec.get('learner')}`"
            if model else "- Model: no longer available",
            f"- Experiment ledger head `{c['ledger_head']}`; "
            f"chain {'intact' if i.ledger_intact else 'BROKEN'}",
            f"- Unavailable measurements: "
            f"{', '.join(map(words, i.config.get('unavailable', []))) or 'none declared'}", "",
            "## Reproducing this", "",
            "Results are deterministic. Upload the same two files, register the same model, start "
            "an investigation of the same slice with the same budget, seed and measurement files, "
            "and the ledger head above will match for the same engine code and library versions.",
            ""]
    return "\n".join(out)
