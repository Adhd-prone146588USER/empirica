"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { LineChart } from "@/charts/line-chart";
import { Figure } from "@/charts/figure";
import { extent } from "@/charts/geometry";
import { Button, Empty, ErrorNote, Facts, Field, LinkButton, Load, Mark, PageHead, Section, StatusMark, Time } from "@/components/ui";
import { ALERTS, MODEL_KINDS, SEVERITY } from "@/lib/dictionary";
import { compact, date, fixed, integer, percent, plural, points, pValue, sliceText } from "@/lib/format";
import type { Alert, Batch, Dataset, MonitorDetail, Monitor, Model } from "@/lib/payloads";
import { isBusy, useAlerts, useDatasets, useInvestigations, useModels, useMonitor, useMonitors, useSend } from "@/lib/queries";
import { InvestigationTable } from "./overview";

const groupName = (g: string) => (g === "overall" ? "All rows" : sliceText(g));

export function MonitorList({ pid }: { pid: string }) {
  const monitors = useMonitors(pid), models = useModels(pid), alerts = useAlerts(pid);
  const root = `/projects/${pid}`;
  return (
    <>
      <PageHead title="Monitoring" actions={<LinkButton kind="primary" href={`${root}/monitoring/new`}>New monitor</LinkButton>}>
        A monitor compares each new batch of data with a reference: are the inputs drifting, and is the error rising, overall and in slices that investigations found?
      </PageHead>
      <Section title="Monitors">
        <Load query={monitors} what="Loading monitors">{(rows) => rows.length ? (
          <div className="scroll"><table><thead><tr><th>Monitor</th><th>Model</th><th>Open alerts</th><th>Created</th></tr></thead>
            <tbody>{rows.map((m) => {
              const model = models.data?.find((x) => x.id === m.model_id);
              const open = alerts.data?.filter((a) => a.monitor_id === m.id && !a.acknowledged_at).length ?? 0;
              return <tr key={m.id}><th scope="row"><Link href={`${root}/monitoring/${m.id}`}>{m.name}</Link></th><td>{model ? `${model.name} v${model.version}` : ""}</td>
                <td>{open ? <Mark tone="bad">{plural(open, "alert")}</Mark> : <span className="quiet-text">None</span>}</td><td className="nowrap"><Time iso={m.created_at} /></td></tr>;
            })}</tbody></table></div>
        ) : <Empty title="No monitors yet" action={<LinkButton kind="primary" href={`${root}/monitoring/new`}>New monitor</LinkButton>}><p>Create one for the model you use, then add each new batch of data as it arrives.</p></Empty>}</Load>
      </Section>
      <Section title="Alerts" note="Across every monitor in this project."><Load query={alerts}>{(rows) => <Alerts rows={rows} root={root} />}</Load></Section>
    </>
  );
}

function Alerts({ rows, root }: { rows: Alert[]; root?: string }) {
  const acknowledge = useSend<string>((id) => ({ path: `/alerts/${id}/acknowledge` }));
  if (!rows.length) return <p className="quiet-text">No alerts.</p>;
  const sorted = [...rows].sort((a, b) => Number(!!a.acknowledged_at) - Number(!!b.acknowledged_at));
  return (
    <>
      <div className="scroll"><table className="alerts"><thead><tr><th>Severity</th><th>Kind</th><th>Alert</th><th>Raised</th><th>State</th></tr></thead>
        <tbody>{sorted.map((a) => (
          <tr key={a.id} className={a.acknowledged_at ? "seen" : undefined}><td><Mark tone={a.severity === "critical" ? "bad" : "waiting"}>{SEVERITY[a.severity]}</Mark></td><td className="nowrap">{ALERTS[a.kind] ?? a.kind}</td>
            <th scope="row" className="wide-cell">{root ? <Link href={`${root}/monitoring/${a.monitor_id}`}>{sliceText(a.message)}</Link> : sliceText(a.message)}</th><td className="nowrap"><Time iso={a.created_at} /></td>
            <td className="nowrap">{a.acknowledged_at ? <>Acknowledged <Time iso={a.acknowledged_at} /></> : <Button busy={acknowledge.isPending && acknowledge.variables === a.id} onClick={() => acknowledge.mutate(a.id)}>Acknowledge<span className="sr"> {a.message}</span></Button>}</td></tr>
        ))}</tbody></table></div>
      {acknowledge.error && <ErrorNote error={acknowledge.error} />}
    </>
  );
}

const SETTINGS = [
  ["psi_threshold", "Drift size that matters (PSI)", "Population stability index above this counts as a material shift.", 0.2],
  ["false_discovery_rate", "False discovery rate", "Drift must also be statistically clear at this rate.", 0.01],
  ["error_increase", "Error increase that matters", "As a rate: 0.03 is 3 points.", 0.03],
  ["alpha", "Significance level for error", "Shared between all groups watched.", 0.01],
  ["missing_increase", "Rise in missing values that matters", "As a rate: 0.05 is 5 points.", 0.05],
] as const;

export function MonitorNew({ pid }: { pid: string }) {
  const router = useRouter();
  const models = useModels(pid), datasets = useDatasets(pid);
  const [name, setName] = useState("");
  const [model, setModel] = useState("");
  const [reference, setReference] = useState("");
  const [values, setValues] = useState<Record<string, string>>(Object.fromEntries(SETTINGS.map(([k, , , v]) => [k, String(v)])));
  const wrong = (k: string) => { const v = Number(values[k]); return !values[k].trim() || !(v >= 0) || (v === 0 && k !== "error_increase") || (k !== "psi_threshold" && v > 1); };
  const create = useSend<void, Monitor>(
    () => ({ path: `/projects/${pid}/monitors`, json: { name, model_id: model, reference_dataset_id: reference, config: Object.fromEntries(SETTINGS.map(([k]) => [k, Number(values[k])])) } }),
    (m) => router.push(`/projects/${pid}/monitoring/${m.id}`));
  return (
    <>
      <PageHead title="New monitor" crumbs={[{ href: `/projects/${pid}/monitoring`, label: "Monitoring" }]} />
      <Section title="What to watch">
        <Load query={models}>{(ms) => <Load query={datasets}>{(ds) => {
          const usable = ms.filter((m) => m.status === "ready" && m.kind !== "forecast"), tables = ds.filter((d) => d.status === "ready" && d.kind === "tabular");
          if (!usable.length || !tables.length) return <Empty title="A monitor needs a model and a reference dataset" action={<LinkButton href={`/projects/${pid}/${usable.length ? "datasets" : "models"}/new`}>{usable.length ? "Upload dataset" : "Register model"}</LinkButton>} />;
          return (
            <form className="form" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
              <Field label="Name">{(ids) => <input {...ids} value={name} maxLength={120} required onChange={(e) => setName(e.target.value)} />}</Field>
              <Field label="Model" hint="Slices that investigations of this exact version found are watched too.">{(ids) => <select {...ids} value={model} onChange={(e) => setModel(e.target.value)}><option value="">Choose a model</option>{usable.map((m) => <option key={m.id} value={m.id}>{m.name} v{m.version} ({MODEL_KINDS[m.kind].toLowerCase()})</option>)}</select>}</Field>
              <Field label="Reference data" hint="What normal looks like. Usually recent data on which you checked the model.">{(ids) => <select {...ids} value={reference} onChange={(e) => setReference(e.target.value)}><option value="">Choose a dataset</option>{tables.map((d) => <option key={d.id} value={d.id}>{d.name} v{d.version}</option>)}</select>}</Field>
              <details className="more"><summary>When to raise an alert</summary><div className="form-grid">{SETTINGS.map(([k, label, hint]) => (
                <Field key={k} label={label} hint={hint} error={wrong(k) ? "Enter a positive number in range." : null}>{(ids) => <input {...ids} inputMode="decimal" value={values[k]} onChange={(e) => setValues({ ...values, [k]: e.target.value })} />}</Field>
              ))}</div></details>
              {create.error && <ErrorNote error={create.error} title="The monitor was not created" />}
              <div><Button type="submit" kind="primary" busy={create.isPending || create.isSuccess} disabled={!name.trim() || !model || !reference || SETTINGS.some(([k]) => wrong(k))}>Create monitor</Button></div>
            </form>
          );
        }}</Load>}</Load>
      </Section>
    </>
  );
}

export function MonitorView({ pid, id }: { pid: string; id: string }) {
  const monitor = useMonitor(id);
  return <Load query={monitor} what="Loading monitor">{(m) => <MonitorPage pid={pid} m={m} />}</Load>;
}

function MonitorPage({ pid, m }: { pid: string; m: MonitorDetail }) {
  const root = `/projects/${pid}`;
  const models = useModels(pid), datasets = useDatasets(pid), investigations = useInvestigations(pid);
  const model = models.data?.find((x) => x.id === m.model_id);
  const reference = datasets.data?.find((d) => d.id === m.reference_dataset_id);
  const related = investigations.data?.filter((i) => i.model_id === m.model_id || i.id === model?.spec.investigation_id) ?? [];
  const versions = models.data?.filter((x) => x.name === model?.name) ?? [];
  const done = m.batches.filter((b) => b.result);
  const c = m.config as Record<string, number>;
  return (
    <>
      <PageHead title={m.name} crumbs={[{ href: `${root}/monitoring`, label: "Monitoring" }]}>
        Watches <Link href={`${root}/models/${m.model_id}`}>{model ? `${model.name} v${model.version}` : "the model"}</Link> against <Link href={`${root}/datasets/${m.reference_dataset_id}`}>{reference ? `${reference.name} v${reference.version}` : "the reference data"}</Link>.
      </PageHead>
      <Section title="Alerts" note="An alert needs a shift that is both large enough to matter and statistically clear."><div aria-live="polite"><Alerts rows={m.alerts} /></div></Section>
      <Section title="Batches"><Batches m={m} datasets={datasets.data ?? []} /></Section>
      {done.length > 0 && <Section title="Error over time" note="Each group is compared with its own error on the reference data."><Trends batches={done} /></Section>}
      {done.length > 0 && <Section title="Input drift" note={`Drift is flagged when PSI is above ${c.psi_threshold} and q is below ${c.false_discovery_rate}.`}><Drift batches={done} threshold={c.psi_threshold} /></Section>}
      <Section title="Model versions" actions={versions.length > 1 && <Link href={`${root}/models/compare?items=${versions.map((v) => `m:${v.id}`).join(",")}`}>Compare side by side</Link>}>
        <div className="scroll"><table><thead><tr><th>Version</th><th>Kind</th><th className="num">Error rate</th><th className="num">ROC AUC</th><th>Registered</th></tr></thead>
          <tbody>{versions.map((v: Model) => <tr key={v.id}><th scope="row"><Link href={`${root}/models/${v.id}`}>{v.name} v{v.version}</Link>{v.id === m.model_id && <span className="fine"> watched here</span>}</th><td>{MODEL_KINDS[v.kind]}</td><td className="num">{percent(v.error_rate)}</td><td className="num">{fixed(v.auc)}</td><td className="nowrap"><Time iso={v.created_at} /></td></tr>)}</tbody></table></div>
      </Section>
      <Section title="Investigations of this model">{related.length ? <InvestigationTable rows={related} root={root} /> : (
        <Empty title="None yet" action={model?.kind !== "repaired" && <LinkButton href={`${root}/investigations/new?model=${m.model_id}`}>Investigate a failure</LinkButton>}><p>If the error rises, an investigation can find out where and why.</p></Empty>
      )}</Section>
      <Section title="Alert settings"><Facts items={SETTINGS.map(([k, label]) => [label, String(c[k] ?? "n/a")])} /></Section>
    </>
  );
}

function Batches({ m, datasets }: { m: MonitorDetail; datasets: Dataset[] }) {
  const [dataset, setDataset] = useState("");
  const [when, setWhen] = useState("");
  const add = useSend<void, Batch>(() => ({ path: `/monitors/${m.id}/batches`, json: { dataset_id: dataset, observed_at: when ? new Date(when).toISOString() : null } }), () => { setDataset(""); setWhen(""); });
  const options = datasets.filter((d) => d.kind === "tabular" && d.status === "ready");
  return (
    <div className="stack-lg">
      {m.batches.length ? (
        <div className="scroll"><table><thead><tr><th>Batch</th><th>Observed</th><th>Status</th><th className="num">Rows</th><th className="num">Error</th><th className="num">Drifted features</th></tr></thead>
          <tbody aria-live="polite">{m.batches.map((b) => {
            const overall = b.result?.performance.find((p) => p.group === "overall");
            return <tr key={b.id}><th scope="row">{b.dataset_name}{b.error && <p className="fine cell-note">{b.error}</p>}</th><td className="nowrap"><Time iso={b.observed_at} /></td><td><StatusMark status={b.status} /></td><td className="num">{integer(b.result?.n)}</td>
              <td className="num">{overall ? percent(overall.error) : b.result && !b.result.labelled ? "No labels" : "n/a"}</td><td className="num">{b.result ? b.result.drift.filter((d) => d.drifted).length : "n/a"}</td></tr>;
          })}</tbody></table></div>
      ) : <p className="quiet-text">No batches yet. Upload a batch as a dataset with the same columns, then add it here. The target column is optional: without it only drift is checked.</p>}
      <form className="inline-form" onSubmit={(e) => { e.preventDefault(); add.mutate(); }}>
        <Field label="Add a batch">{(ids) => <select {...ids} value={dataset} onChange={(e) => setDataset(e.target.value)}><option value="">Choose a dataset</option>{options.map((d) => <option key={d.id} value={d.id}>{d.name} v{d.version}</option>)}</select>}</Field>
        <Field label="Observed at (optional)">{(ids) => <input {...ids} type="datetime-local" value={when} onChange={(e) => setWhen(e.target.value)} />}</Field>
        <Button type="submit" busy={add.isPending} disabled={!dataset}>Add batch</Button>
      </form>
      {add.error && <ErrorNote error={add.error} title="The batch was not added" />}
      {m.batches.some((b) => isBusy(b.status)) && <p role="status" className="quiet-text">Comparing with the reference.</p>}
    </div>
  );
}

function Trends({ batches }: { batches: Batch[] }) {
  const groups = [...new Set(batches.flatMap((b) => b.result!.performance.map((p) => p.group)))];
  if (!groups.length) return <p>No batch has labels, so error cannot be measured. Drift is checked below.</p>;
  const all = batches.flatMap((b) => b.result!.performance);
  const y = extent(all.flatMap((p) => [p.error, p.reference_error]), [0], 0.12);
  return (
    <div className="two">{groups.map((g) => {
      const rows = batches.flatMap((b, i) => { const p = b.result!.performance.find((x) => x.group === g); return p ? [{ i, b, p }] : []; });
      const last = rows[rows.length - 1].p;
      return (
        <Figure key={g} title={groupName(g)} note={last.degraded ? "Error has risen in the latest batch." : "No significant rise in the latest batch."}
          table={{ head: ["Batch", "Error", "Reference", "Change", "p", "Rows"], rows: rows.map(({ b, p }) => [b.dataset_name, percent(p.error), percent(p.reference_error), points(p.change), pValue(p.p_value), integer(p.n)]) }}>
          <LineChart height={210} x={[0, Math.max(1, batches.length - 1)]} y={y} xLabel="" yLabel="Error rate" xFormat={(v) => date(batches[v]?.observed_at ?? batches[0].observed_at)} yFormat={(v) => `${Math.round(100 * v)}%`}
            xTicks={batches.map((_, i) => ({ value: i, label: `Batch ${i + 1}` }))} at={(x) => batches[x].dataset_name}
            references={[{ y: last.reference_error, label: `Reference ${percent(last.reference_error)}` }]}
            summary={`${groupName(g)}: error ${percent(last.error)} in the latest batch against ${percent(last.reference_error)} on the reference.`}
            series={[{ id: g, name: "error", color: "var(--series-1)", shape: "circle", points: rows.map(({ i, p }) => ({ x: i, y: p.error })) }]} />
        </Figure>
      );
    })}</div>
  );
}

function Drift({ batches, threshold }: { batches: Batch[]; threshold: number }) {
  const [id, setId] = useState<string | null>(null);
  const batch = batches.find((b) => b.id === id) ?? batches[batches.length - 1];
  const top = Math.max(threshold * 1.5, ...batches.flatMap((b) => b.result!.drift.map((d) => d.psi)));
  const history = (feature: string) => batches.map((b) => b.result!.drift.find((d) => d.feature === feature));
  return (
    <div className="stack">
      <div className="narrow"><Field label="Batch">{(ids) => <select {...ids} value={batch.id} onChange={(e) => setId(e.target.value)}>{batches.map((b, i) => <option key={b.id} value={b.id}>{i + 1}. {b.dataset_name}</option>)}</select>}</Field></div>
      <div className="scroll"><table className="drift">
        <thead><tr><th>Feature</th><th className="num">PSI</th><th className="num">q</th><th className="num">Reference mean</th><th className="num">Batch mean</th><th>State</th><th>PSI in every batch</th></tr></thead>
        <tbody>{batch.result!.drift.map((d) => (
          <tr key={d.feature}><th scope="row">{d.feature}</th><td className="num">{fixed(d.psi, 3)}</td><td className="num">{pValue(d.q_value)}</td><td className="num">{compact(d.reference_mean)}</td><td className="num">{compact(d.batch_mean)}</td>
            <td>{d.drifted ? <Mark tone="waiting">Drifted</Mark> : <span className="quiet-text">Stable</span>}</td>
            <td><Spark label={`PSI by batch: ${history(d.feature).map((h) => (h ? fixed(h.psi, 2) : "none")).join(", ")}`} values={history(d.feature).map((h) => h?.psi ?? 0)} top={top} threshold={threshold} flagged={history(d.feature).map((h) => !!h?.drifted)} /></td></tr>
        ))}</tbody></table></div>
    </div>
  );
}

/** Small columns against the alert threshold. Flagged batches are filled, the others outlined. */
function Spark({ values, top, threshold, flagged, label }: { values: number[]; top: number; threshold: number; flagged: boolean[]; label: string }) {
  const h = 30, w = 11;
  const y = (v: number) => h - (h - 2) * Math.min(1, v / top);
  const width = Math.max(48, values.length * (w + 3));
  return (
    <svg className="spark" width={width} height={h + 1} role="img" aria-label={label}>
      {values.map((v, i) => <rect key={i} className={flagged[i] ? "flagged" : ""} x={i * (w + 3) + 0.5} width={w - 1} y={Math.min(y(v), h - 1.5)} height={Math.max(1.5, h - y(v))} />)}
      <line className="reference" x1="0" x2={width} y1={y(threshold)} y2={y(threshold)} />
      <line className="axis" x1="0" x2={width} y1={h} y2={h} />
    </svg>
  );
}
