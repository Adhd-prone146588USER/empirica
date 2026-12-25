"use client";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { BeliefTrajectory, PredictionMatrix } from "@/charts/evidence-charts";
import { LineageSection } from "@/features/investigations/workbench";
import { Empty, ErrorNote, Facts, Field, Hash, LinkButton, Load, Mark, Notice, PageHead, Section, Time } from "@/components/ui";
import { ApiError } from "@/lib/api";
import { BELIEF, causeName, experimentName, EXPERIMENTS, familyName, settingName, words } from "@/lib/dictionary";
import { formatOutcome, interpret } from "@/lib/evidence";
import { bits, duration, fixed, integer, plural, probability, upperFirstText } from "@/lib/format";
import type { ExperimentListItem } from "@/lib/payloads";
import { useExperiments, useInvestigation } from "@/lib/queries";

const outcome = (e: ExperimentListItem) => (e.record.outcome === null ? "Failed" : formatOutcome(e.name, e.record.outcome));
const interval = (e: ExperimentListItem) => (e.record.outcome === null ? "n/a" : `${formatOutcome(e.name, e.record.ci_low)} to ${formatOutcome(e.name, e.record.ci_high)}`);
const State = ({ e }: { e: ExperimentListItem }) => (e.status === "completed" ? <Mark tone="good">Completed</Mark> : <Mark tone="bad">Failed</Mark>);
const MOST = 5;

export function ExperimentExplorer({ pid }: { pid: string }) {
  const experiments = useExperiments(pid);
  const params = useSearchParams();
  const router = useRouter();
  const root = `/projects/${pid}`;
  const get = (k: string) => params.get(k) ?? "";
  const set = (k: string, v: string) => {
    const next = new URLSearchParams(params);
    if (v) next.set(k, v); else next.delete(k);
    router.replace(`${root}/experiments?${next}`, { scroll: false });
  };
  const picked = get("compare").split(",").filter(Boolean);
  const toggle = (id: string) => set("compare", (picked.includes(id) ? picked.filter((p) => p !== id) : [...picked, id]).join(","));
  return (
    <>
      <PageHead title="Experiments">Every experiment that investigations in this project have run, with its outcome and full record.</PageHead>
      <Load query={experiments} what="Loading experiments">{(rows) => {
        if (!rows.length) return <Section title="Results"><Empty title="No experiments yet" action={<LinkButton href={`${root}/investigations/new`}>New investigation</LinkButton>}><p>Experiments are recorded when an investigation finishes.</p></Empty></Section>;
        const shown = rows.filter((e) => (!get("name") || e.name === get("name")) && (!get("status") || e.status === get("status")) && (!get("investigation") || e.investigation_id === get("investigation")));
        const names = [...new Set(rows.map((e) => e.name))].sort((a, b) => experimentName(a).localeCompare(experimentName(b)));
        const owners = [...new Map(rows.map((e) => [e.investigation_id, e.investigation_name]))];
        const chosen = picked.map((id) => rows.find((e) => e.id === id)).filter((e): e is ExperimentListItem => !!e);
        return (
          <>
            <Section title="Results" note={`${plural(shown.length, "experiment")} shown. Tick two or more to compare them.`}>
              <div className="stack">
                <div className="filters">
                  <Field label="Experiment">{(ids) => <select {...ids} value={get("name")} onChange={(e) => set("name", e.target.value)}><option value="">All</option>{names.map((n) => <option key={n} value={n}>{experimentName(n)}</option>)}</select>}</Field>
                  <Field label="Status">{(ids) => <select {...ids} value={get("status")} onChange={(e) => set("status", e.target.value)}><option value="">All</option><option value="completed">Completed</option><option value="failed">Failed</option></select>}</Field>
                  <Field label="Investigation">{(ids) => <select {...ids} value={get("investigation")} onChange={(e) => set("investigation", e.target.value)}><option value="">All</option>{owners.map(([id, n]) => <option key={id} value={id}>{n}</option>)}</select>}</Field>
                </div>
                {shown.length ? (
                  <div className="scroll"><table>
                    <thead><tr><th><span className="sr">Compare</span></th><th>Experiment</th><th className="num">Outcome</th><th className="num">95% interval</th><th className="num">Rows</th><th className="num">Cost</th><th>Status</th><th>Investigation</th><th>Recorded</th></tr></thead>
                    <tbody>{shown.map((e) => (
                      <tr key={e.id}>
                        <td><input type="checkbox" aria-label={`Compare ${experimentName(e.name)} from ${e.investigation_name}`} checked={picked.includes(e.id)} disabled={!picked.includes(e.id) && picked.length >= MOST} onChange={() => toggle(e.id)} /></td>
                        <th scope="row"><Link href={`${root}/experiments/${e.id}`}>{experimentName(e.name)}</Link></th>
                        <td className="num">{outcome(e)}</td><td className="num">{interval(e)}</td><td className="num">{integer(e.record.n)}</td><td className="num">{fixed(e.record.cost, 1)}</td>
                        <td><State e={e} /></td><td><Link href={`${root}/investigations/${e.investigation_id}`}>{e.investigation_name}</Link></td><td className="nowrap"><Time iso={e.created_at} /></td>
                      </tr>
                    ))}</tbody></table></div>
                ) : <Empty title="No experiment matches these filters"><p>Set a filter back to All to see more.</p></Empty>}
              </div>
            </Section>
            {chosen.length > 0 && <Section title="Side by side" note={`Up to ${MOST}.`}>{chosen.length < 2 ? <p>Tick one more experiment to compare.</p> : <Compare items={chosen} root={root} />}</Section>}
          </>
        );
      }}</Load>
    </>
  );
}

function Compare({ items, root }: { items: ExperimentListItem[]; root: string }) {
  const top = (e: ExperimentListItem) => { const [c, p] = Object.entries(e.record.posterior_after).sort((a, b) => b[1] - a[1])[0]; return `${causeName(c)}, ${probability(p)}`; };
  const rows: [string, (e: ExperimentListItem) => React.ReactNode][] = [
    ["Investigation", (e) => e.investigation_name], ["Order", (e) => `Number ${e.sequence + 1}`],
    ["Outcome", (e) => <b>{outcome(e)}</b>], ["What it measures", (e) => EXPERIMENTS[e.name]?.measures], ["95% interval", interval],
    ["Rows", (e) => integer(e.record.n)], ["Changed", (e) => upperFirstText(e.record.intervention)], ["Compared with", (e) => upperFirstText(e.record.control)],
    ["Leading cause afterwards", top], ["Expected information", (e) => bits(e.record.expected_bits[e.name])], ["Cost", (e) => fixed(e.record.cost, 1)],
    ["Model fits", (e) => integer(e.record.model_fits)], ["Time", (e) => duration(e.seconds)], ["Random seed", (e) => String(e.record.seed)],
    ["Model family", (e) => familyName(String(e.record.learner.family))],
    ["Data", (e) => <Hash value={e.record.dataset_version} label="data hash" />], ["Engine code", (e) => <Hash value={e.record.code_version} label="engine code hash" />],
  ];
  return (
    <div className="stack">
      {new Set(items.map((e) => e.name)).size > 1 && <Notice><p>These are different experiments, so their outcomes measure different things.</p></Notice>}
      <div className="scroll"><table className="compare">
        <thead><tr><td />{items.map((e) => <th key={e.id} scope="col"><Link href={`${root}/experiments/${e.id}`}>{experimentName(e.name)}</Link></th>)}</tr></thead>
        <tbody>{rows.map(([label, cell]) => <tr key={label}><th scope="row">{label}</th>{items.map((e) => <td key={e.id}>{cell(e)}</td>)}</tr>)}</tbody>
      </table></div>
    </div>
  );
}

export function ExperimentView({ pid, id }: { pid: string; id: string }) {
  const experiments = useExperiments(pid);
  return (
    <Load query={experiments} what="Loading experiment">{(rows) => {
      const e = rows.find((x) => x.id === id);
      return e ? <Detail pid={pid} e={e} />
        : <><ErrorNote error={new ApiError("This experiment does not exist, or its investigation was run again and recorded new ones.", 404)} /><p className="spaced"><Link href={`/projects/${pid}/experiments`}>All experiments</Link></p></>;
    }}</Load>
  );
}

function Detail({ pid, e }: { pid: string; e: ExperimentListItem }) {
  const root = `/projects/${pid}`;
  const r = e.record;
  const investigation = useInvestigation(e.investigation_id);
  const causes = Object.keys(r.posterior_after).sort((a, b) => r.posterior_after[b] - r.posterior_after[a]);
  const considered = Object.entries(r.expected_bits).sort((a, b) => b[1] - a[1]);
  return (
    <>
      <PageHead title={experimentName(e.name)} status={<State e={e} />} crumbs={[{ href: `${root}/experiments`, label: "Experiments" }, { href: `${root}/investigations/${e.investigation_id}`, label: e.investigation_name }]}>
        Experiment {e.sequence + 1} of this investigation, recorded <Time iso={e.created_at} />.
      </PageHead>
      <Section title="Result">
        <div className="stack-lg">
          <Facts items={[[EXPERIMENTS[e.name]?.measures ?? "Outcome", outcome(e)], ["95% interval", interval(e)], ["Rows", integer(r.n)], ["Cost", fixed(r.cost, 1)]]} />
          <p className="prose">{interpret(r)}</p>
          <div className="lines"><Facts items={[["Changed", upperFirstText(r.intervention)], ["Compared with", upperFirstText(r.control)], ["Meant to test", r.hypotheses_tested.map(causeName).join("; ") || "Used as a placebo check"]]} /></div>
        </div>
      </Section>
      {investigation.data?.conclusion && r.outcome !== null && (
        <Section title="Predicted and observed" note="The upright line is the result. Each marker is what a cause predicts, with one standard deviation either side.">
          <PredictionMatrix conclusion={investigation.data.conclusion} rows={investigation.data.conclusion.landscape.filter((l) => l.experiment === e.name)} caption={`Predictions for ${experimentName(e.name)}`} />
        </Section>
      )}
      <Section title="Effect on belief">
        <div className="stack-lg">
          <BeliefTrajectory records={[r]} leading={causes[0]} />
          <div className="scroll"><table>
            <thead><tr><th>Cause</th><th className="num">Before</th><th className="num">After</th><th>Standing after this experiment</th></tr></thead>
            <tbody>{causes.map((c) => <tr key={c}><th scope="row">{causeName(c)}</th><td className="num">{probability(r.posterior_before[c] ?? 0)}</td><td className="num">{probability(r.posterior_after[c])}</td><td>{BELIEF[r.hypothesis_status[c]] ?? words(r.hypothesis_status[c] ?? "")}</td></tr>)}</tbody>
          </table></div>
        </div>
      </Section>
      {considered.length > 0 && (
        <Section title="Why this experiment" note="Expected information from each option still open when this one was chosen.">
          <div className="scroll"><table><thead><tr><th>Option</th><th className="num">Expected information</th></tr></thead><tbody>{considered.map(([n, b]) => <tr key={n}><th scope="row">{experimentName(n)}{n === e.name && " (chosen)"}</th><td className="num">{bits(b)}</td></tr>)}</tbody></table></div>
        </Section>
      )}
      <Section title="Provenance" note="Each entry's hash covers the entry before it, so a later change to any record can be detected.">
        <div className="lines"><Facts items={[
          ["Entry hash", <Hash key="1" value={e.entry_hash} label="entry hash" />], ["Previous entry", /^0+$/.test(e.previous_hash) ? "None, this is the first" : <Hash key="2" value={e.previous_hash} label="previous entry hash" />],
          ["Data version", <Hash key="3" value={r.dataset_version} label="data version" />], ["Engine code", <Hash key="4" value={r.code_version} label="engine code hash" />],
          ["Engine experiment", <code key="5">{r.experiment_id}</code>], ["Engine run", <code key="6">{r.investigation_id}</code>], ["Random seed", String(r.seed)],
          ["Model family", familyName(String(r.learner.family))],
          ...Object.entries(r.learner).filter(([k]) => k !== "family").map(([k, v]) => [settingName(k), String(v)] as [string, string]),
          ["Model fits", integer(r.model_fits)], ["Time for this experiment", duration(e.seconds)],
          ...(investigation.data?.job?.cpu_seconds != null ? [["Last job: processor time", duration(investigation.data.job.cpu_seconds)] as [string, string]] : []),
          ...(investigation.data?.job?.peak_memory_mb != null ? [["Last job: peak memory", `${integer(investigation.data.job.peak_memory_mb)} MB`] as [string, string]] : []),
          ...Object.entries(r.detail).map(([k, v]) => [k === "feature" ? "Feature concerned" : words(k), k === "feature" && investigation.data?.conclusion?.suspect_feature === v ? investigation.data.conclusion.suspect_feature_name : String(v)] as [string, string]),
        ]} /></div>
      </Section>
      {investigation.data ? <LineageSection pid={pid} d={investigation.data} current={e.id} /> : investigation.error && <Section title="Lineage"><ErrorNote error={investigation.error} retry={() => investigation.refetch()} /></Section>}
    </>
  );
}
