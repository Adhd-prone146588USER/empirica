"use client";
import Link from "next/link";
import { useState } from "react";
import { BeliefTrajectory, PredictionMatrix } from "@/charts/evidence-charts";
import { Button, Facts, Hash, Section } from "@/components/ui";
import { causeName, experimentName, EXPERIMENTS, MEASUREMENTS } from "@/lib/dictionary";
import { formatOutcome, interpret, whyRejected } from "@/lib/evidence";
import { bits, fixed, integer, list, probability, upperFirstText } from "@/lib/format";
import type { Conclusion, Experiment, InvestigationDetail } from "@/lib/payloads";
import { LedgerState } from "./verdict";

type View = "run" | "before" | "not_run";

export function Evidence({ d, c, root }: { d: InvestigationDetail; c: Conclusion; root: string }) {
  const records = d.experiments.map((e) => e.record);
  const ran = c.landscape.filter((r) => r.observed !== null && !(r.experiment in c.observations));
  const before = c.landscape.filter((r) => r.experiment in c.observations);
  const rest = c.landscape.filter((r) => r.observed === null);
  // Show tests in the order they were run.
  const order = new Map(d.experiments.map((e) => [e.name, e.sequence]));
  ran.sort((a, b) => (order.get(a.experiment) ?? 0) - (order.get(b.experiment) ?? 0));
  const [view, setView] = useState<View>(ran.length ? "run" : "before");
  const views: [View, string, typeof ran][] = [["run", "Experiments run", ran], ["before", "Seen beforehand", before], ["not_run", "Not run", rest]];
  const rows = views.find(([v]) => v === view)![2];
  return (
    <>
      <Section title="Predicted and observed" note={<>
        <p>Each row is a cause. The marker is the result it predicts for a test, with one standard deviation either side.</p>
        <p>The upright line is what the test showed. A cause that misses the line has evidence against it.</p>
      </>}>
        <div className="stack">
          <div className="segments" role="group" aria-label="Which tests to show">
            {views.filter(([, , r]) => r.length).map(([v, label, r]) => <button key={v} type="button" aria-pressed={view === v} onClick={() => setView(v)}>{label} ({r.length})</button>)}
          </div>
          {view === "not_run" && <p className="fine">These were not needed, too expensive or unavailable. Where the predictions lie apart, the test could still separate causes.</p>}
          <PredictionMatrix conclusion={c} rows={rows} caption={`What each cause predicts for ${rows.length} tests, against what was observed`} />
        </div>
      </Section>
      <Section title="Change in belief"><BeliefTrajectory records={records} leading={c.leading} /></Section>
      <Section title="Experiment log" note={<><p>In the order they ran. Each was chosen for the information it was expected to give.</p></>}>
        {d.experiments.length ? <ol className="log">{d.experiments.map((e) => <LogEntry key={e.id} e={e} root={root} />)}</ol> : <p>No experiment was run.</p>}
      </Section>
      <Rejected c={c} />
      <Section title="Record" note="Enough to repeat the investigation and get the same ledger.">
        <div className="lines"><Facts items={[
          ["Experiment ledger", <LedgerState key="l" d={d} c={c} />],
          ["Engine run", <code key="e">{c.engine_id}</code>],
          ["Random seed", String(d.config.seed ?? 0)],
          ["Engine code", records[0] ? <Hash key="c" value={records[0].code_version} label="engine code hash" /> : "n/a"],
          ["Ruled out beforehand", d.config.unavailable?.length ? list(d.config.unavailable.map((u) => MEASUREMENTS[u]?.need.toLowerCase() ?? u)) : "Nothing"],
          ["Project history used", d.config.use_history ? "Yes" : "No"],
          ["Feature whose link to the label changed most", c.suspect_feature_name],
        ]} /></div>
      </Section>
    </>
  );
}

function LogEntry({ e, root }: { e: Experiment; root: string }) {
  const r = e.record;
  const expected = r.expected_bits[r.experiment];
  const others = Object.values(r.expected_bits);
  const failed = r.status !== "completed" || r.outcome === null;
  return (
    <li>
      <h3><Link href={`${root}/experiments/${e.id}`}>{experimentName(e.name)}</Link></h3>
      <p>{failed ? <b>Did not finish</b> : <><b>{EXPERIMENTS[e.name]?.measures ?? "Outcome"}: {formatOutcome(e.name, r.outcome)}</b> <span className="quiet-text">(95% interval {formatOutcome(e.name, r.ci_low)} to {formatOutcome(e.name, r.ci_high)}, {integer(r.n)} rows)</span></>}</p>
      <p className="prose">{interpret(r)}</p>
      <dl className="log-facts">
        <div><dt>Changed</dt><dd>{upperFirstText(r.intervention)}</dd></div>
        <div><dt>Compared with</dt><dd>{upperFirstText(r.control)}</dd></div>
        <div><dt>Expected information</dt><dd>{expected === undefined ? "Chosen to separate a remaining rival" : `${bits(expected)}${expected >= Math.max(...others) - 1e-9 ? `, the most of ${others.length}` : ""}`}</dd></div>
        <div><dt>Cost</dt><dd>{fixed(r.cost, 1)}</dd></div>
      </dl>
    </li>
  );
}

function Rejected({ c }: { c: Conclusion }) {
  const out = c.causes.filter((x) => x.rejected && x.cause !== "none_of_the_above");
  const none = c.causes.find((x) => x.cause === "none_of_the_above" && x.rejected);
  const [all, setAll] = useState(false);
  if (!out.length && !none) return null;
  const shown = all ? out : out.slice(0, 4);
  return (
    <Section title="Explanations rejected" note="Probability below 2%, and the tests they failed.">
      <div className="stack">
        <ul className="rejections">
          {shown.map((x) => {
            const misses = whyRejected(x.cause, c);
            return (
              <li key={x.cause}>
                <h3>{causeName(x.cause)} <span className="fine nowrap">{probability(x.probability)}</span></h3>
                {misses.length
                  ? misses.map((m) => <p key={m.experiment}>{experimentName(m.experiment)}{m.experiment.startsWith("obs_") && " (seen beforehand)"}: predicts about {formatOutcome(m.experiment, m.predicted)}, observed {formatOutcome(m.experiment, m.observed)}.</p>)
                  : <p>No single test rules it out, but it fits the results together much worse than the leading cause.</p>}
              </li>
            );
          })}
          {all && none && <li><h3>{causeName(none.cause)} <span className="fine nowrap">{probability(none.probability)}</span></h3><p>At least one listed cause fits the results well enough that an unlisted one is not needed.</p></li>}
        </ul>
        {!all && out.length + (none ? 1 : 0) > shown.length && <Button kind="text" onClick={() => setAll(true)}>Show all {out.length + (none ? 1 : 0)}</Button>}
      </div>
    </Section>
  );
}
