"use client";
import Link from "next/link";
import { useState } from "react";
import { Button, Empty, ErrorNote, LinkButton, Load, Mark, PageHead, Progress, Section, StatusMark, Time } from "@/components/ui";
import { causeName, experimentName, JOBS, stageName, VERDICTS } from "@/lib/dictionary";
import { formatOutcome } from "@/lib/evidence";
import { plural, sliceText } from "@/lib/format";
import type { Investigation, Job } from "@/lib/payloads";
import { isBusy, useAlerts, useDatasets, useExperiments, useInvestigations, useJobs, useModels, useProject, useSend } from "@/lib/queries";

export function JobLine({ job }: { job: Job }) {
  const cancel = useSend(() => ({ path: `/jobs/${job.id}/cancel` }));
  const p = job.progress;
  const stage = job.status === "queued" ? "Waiting for a worker" : stageName(p?.stage);
  const counted = p?.total && p.total > 1 ? `, ${p.done ?? 0} of ${p.total}` : "";
  return (
    <div className="job">
      <p><b>{JOBS[job.kind] ?? job.kind}</b> <span className="quiet-text">{stage}{counted}</span></p>
      <div className="job-bar">
        <Progress label={JOBS[job.kind] ?? job.kind} done={p?.done ?? 0} total={job.status === "queued" || !p?.total || p.total === 1 ? 0 : p.total} />
        <Button kind="text" busy={cancel.isPending || cancel.isSuccess} onClick={() => cancel.mutate()}>{cancel.isSuccess ? "Stopping" : "Cancel"}</Button>
      </div>
      {cancel.error && <ErrorNote error={cancel.error} />}
    </div>
  );
}

export function investigationResult(i: Investigation): string {
  if (i.status === "completed" && i.verdict) {
    return i.verdict === "supported" && i.leading ? causeName(i.leading) : VERDICTS[i.verdict]?.short ?? i.verdict;
  }
  if (i.status === "no_failure_found") return "No group of rows was confirmed to fail";
  return "";
}

export function Overview({ pid }: { pid: string }) {
  const project = useProject(pid);
  const datasets = useDatasets(pid), models = useModels(pid), investigations = useInvestigations(pid);
  const experiments = useExperiments(pid), jobs = useJobs(pid), alerts = useAlerts(pid);
  const [allAlerts, setAllAlerts] = useState(false);
  const root = `/projects/${pid}`;
  if (project.error && !project.data) return <ErrorNote error={project.error} retry={() => project.refetch()} />;
  const waiting = investigations.data?.filter((i) => ["awaiting_measurement", "slices_ready", "failed"].includes(i.status)) ?? [];
  const open = alerts.data?.filter((a) => !a.acknowledged_at) ?? [];
  const broken = [
    ...(datasets.data ?? []).filter((d) => d.status === "failed").map((d) => ({ id: d.id, href: `${root}/datasets/${d.id}`, name: d.name, error: d.error })),
    ...(models.data ?? []).filter((m) => m.status === "failed").map((m) => ({ id: m.id, href: `${root}/models/${m.id}`, name: m.name, error: m.error })),
  ];
  const quiet = investigations.data && alerts.data && !waiting.length && !open.length && !broken.length;
  return (
    <>
      <PageHead title={project.data?.name ?? "Project"}
        actions={<LinkButton kind="primary" href={`${root}/investigations/new`}>New investigation</LinkButton>}>
        {project.data?.description}
      </PageHead>
      <Section title="Needs attention">
        {!investigations.data && <Load query={investigations}>{() => null}</Load>}
        {!alerts.data && investigations.data && <Load query={alerts}>{() => null}</Load>}
        {quiet && <p className="quiet-text">Nothing is waiting for you.</p>}
        <ul className="lines-list">
          {waiting.map((i) => (
            <li key={i.id}><StatusMark status={i.status} /><span><Link href={`${root}/investigations/${i.id}`}>{i.name}</Link>{i.error && <span className="fine"> {i.error}</span>}</span></li>
          ))}
          {broken.map((b) => <li key={b.id}><StatusMark status="failed" /><span><Link href={b.href}>{b.name}</Link> <span className="fine">{b.error}</span></span></li>)}
          {(allAlerts ? open : open.slice(0, 5)).map((a) => (
            <li key={a.id}><Mark tone={a.severity === "critical" ? "bad" : "waiting"}>{a.severity === "critical" ? "Critical alert" : "Alert"}</Mark><Link href={`${root}/monitoring/${a.monitor_id}`}>{sliceText(a.message)}</Link></li>
          ))}
        </ul>
        {open.length > 5 && !allAlerts && <Button kind="text" onClick={() => setAllAlerts(true)}>Show all {open.length} alerts</Button>}
      </Section>
      <Section title="Running now" note="Updates by itself.">
        <Load query={jobs}>{(rows) => {
          const active = rows.filter((j) => isBusy(j.status)).reverse();
          return <div className="stack" aria-live="polite">{active.length ? active.map((j) => <JobLine key={j.id} job={j} />) : <p className="quiet-text">No jobs are running.</p>}</div>;
        }}</Load>
      </Section>
      <Section title="Recent investigations" actions={<Link href={`${root}/investigations`}>All investigations</Link>}>
        <Load query={investigations}>{(rows) => rows.length ? <InvestigationTable rows={rows.slice(0, 5)} root={root} /> : (
          <Empty title="No investigations yet" action={<LinkButton href={models.data?.some((m) => m.status === "ready") ? `${root}/investigations/new` : `${root}/datasets`}>{models.data?.some((m) => m.status === "ready") ? "New investigation" : "Go to datasets"}</LinkButton>}>
            <p>{!datasets.data?.length ? "Start by uploading the training data and the data on which the model does worse." : !models.data?.length ? "Your data is here. Next, register a model." : "Pick a model and a dataset on which it does worse than expected."}</p>
          </Empty>
        )}</Load>
      </Section>
      <Section title="Recent experiments" actions={<Link href={`${root}/experiments`}>All experiments</Link>}>
        <Load query={experiments}>{(rows) => rows.length ? (
          <div className="scroll"><table>
            <thead><tr><th>Experiment</th><th className="num">Outcome</th><th>Investigation</th><th>Ran</th></tr></thead>
            <tbody>{rows.slice(0, 6).map((e) => (
              <tr key={e.id}><th scope="row"><Link href={`${root}/experiments/${e.id}`}>{experimentName(e.name)}</Link></th>
                <td className="num">{e.record.outcome === null ? "Failed" : formatOutcome(e.name, e.record.outcome)}</td><td>{e.investigation_name}</td><td className="nowrap"><Time iso={e.created_at} /></td></tr>
            ))}</tbody>
          </table></div>
        ) : <p className="quiet-text">Experiments appear here when an investigation finishes.</p>}</Load>
      </Section>
      <Section title="Contents">
        <p>{plural(datasets.data?.length ?? 0, "dataset version")}, {plural(models.data?.length ?? 0, "model version")} and {plural(investigations.data?.length ?? 0, "investigation")}.</p>
      </Section>
    </>
  );
}

export function InvestigationTable({ rows, root }: { rows: Investigation[]; root: string }) {
  return (
    <div className="scroll"><table>
      <thead><tr><th>Investigation</th><th>Status</th><th>Result</th><th>Created</th></tr></thead>
      <tbody>{rows.map((i) => (
        <tr key={i.id}>
          <th scope="row"><Link href={`${root}/investigations/${i.id}`}>{i.name}</Link>{i.slice_description && <p className="fine cell-note">{sliceText(i.slice_description)}</p>}</th>
          <td><StatusMark status={i.status} /></td><td className="wide-cell">{investigationResult(i)}</td><td className="nowrap"><Time iso={i.created_at} /></td>
        </tr>
      ))}</tbody>
    </table></div>
  );
}
