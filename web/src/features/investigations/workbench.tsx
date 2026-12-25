"use client";
import Link from "next/link";
import { useState } from "react";
import { Lineage } from "@/charts/lineage";
import { JobLine } from "@/features/overview";
import { Button, ErrorNote, LinkButton, Loading, Notice, PageHead, Section, StatusMark } from "@/components/ui";
import { download } from "@/lib/api";
import { stageName } from "@/lib/dictionary";
import { sliceText } from "@/lib/format";
import { investigationLineage } from "@/lib/lineage";
import type { InvestigationDetail } from "@/lib/payloads";
import { isBusy, useDatasets, useModels, useRepairs, useSend } from "@/lib/queries";
import { ChooseSlice, SliceSummary, SliceTable } from "./discovery";
import { Evidence } from "./evidence";
import { MeasurementPanel } from "./measurement";
import { Verdict } from "./verdict";

const STEPS = ["Find slices", "Choose one", "Test causes", "Conclude"];
function stepOf(d: InvestigationDetail): number {
  if (d.status === "completed" || d.status === "no_failure_found") return 4;
  if (d.slice_index !== null) return 2;
  return d.status === "slices_ready" ? 1 : 0;
}

function Protocol({ d }: { d: InvestigationDetail }) {
  const at = stepOf(d);
  return (
    <ol className="protocol" aria-label="Progress of the investigation">
      {STEPS.map((s, i) => (
        <li key={s} className={i < at ? "done" : i === at ? "now" : undefined} aria-current={i === at ? "step" : undefined}>{s}{i < at && <span className="sr"> (done)</span>}</li>
      ))}
    </ol>
  );
}

export function Workbench({ pid, d }: { pid: string; d: InvestigationDetail }) {
  const root = `/projects/${pid}`;
  const models = useModels(pid), datasets = useDatasets(pid);
  const model = models.data?.find((m) => m.id === d.model_id);
  const dataset = datasets.data?.find((x) => x.id === d.deployment_dataset_id);
  const retry = useSend(() => ({ path: `/investigations/${d.id}/retry` }));
  const stopped = d.status === "failed" || d.status === "cancelled";
  const open = d.measurements.find((m) => m.status === "open");
  const chosen = d.slice_index !== null ? d.discovery?.findings[d.slice_index] : undefined;
  return (
    <>
      <PageHead title={d.name} crumbs={[{ href: `${root}/investigations`, label: "Investigations" }]} status={<span aria-live="polite"><StatusMark status={d.status} /></span>}
        actions={d.status === "completed" && <><Export id={d.id} /><LinkButton kind="primary" href={`${root}/investigations/${d.id}/repairs`}>Repairs</LinkButton></>}>
        Why <Link href={`${root}/models/${d.model_id}`}>{model ? `${model.name} v${model.version}` : "the model"}</Link> fails on <Link href={`${root}/datasets/${d.deployment_dataset_id}`}>{dataset ? `${dataset.name} v${dataset.version}` : "the deployment data"}</Link>
        {chosen && <> where {sliceText(chosen.description)}</>}.
      </PageHead>
      <Protocol d={d} />

      {isBusy(d.status) && (
        <Section title="Working" note={d.slice_index === null ? "Usually under a minute." : "Usually a few minutes. You can leave this page; the work goes on."}>
          <div className="stack" aria-live="polite">
            {d.job && isBusy(d.job.status) ? <JobLine job={d.job} /> : <Loading what="Waiting for a worker" />}
            <p className="prose quiet-text">{d.slice_index === null
              ? "Part of the deployment data is searched for groups of rows with high error. Each group found is then checked on rows the search did not see."
              : "Each cause is planted in copies of your data to learn what every experiment would then show. After that, the most informative experiments are run on the real data, one at a time."}</p>
          </div>
        </Section>
      )}

      {stopped && (
        <Section title={d.status === "failed" ? "What went wrong" : "Stopped"}>
          <div className="stack">
            <Notice tone={d.status === "failed" ? "bad" : "quiet"} title={d.status === "failed" ? "The investigation failed" : "The investigation was cancelled"}>
              <p>{d.error ?? "No reason was recorded."}</p>
              {d.job?.progress?.stage && <p className="fine">It stopped at: {stageName(d.job.progress.stage)}.</p>}
              <p>You can run it again. Simulations that had finished are reused.</p>
              <Button kind="primary" busy={retry.isPending || retry.isSuccess} onClick={() => retry.mutate()}>Run again</Button>
            </Notice>
            {retry.error && <ErrorNote error={retry.error} />}
          </div>
        </Section>
      )}

      {d.status === "awaiting_measurement" && open && <MeasurementPanel key={open.id} m={open} error={d.error} target={model?.spec.target} />}
      {d.status === "slices_ready" && d.discovery && <ChooseSlice d={d} root={root} discovery={d.discovery} model={model} />}
      {d.status === "no_failure_found" && d.discovery && (
        <Section title="Result">
          <div className="stack">
            <Notice tone="good" title="No group of rows was confirmed to fail">
              <p>{d.discovery.findings.length
                ? "The search found candidates, but none held up on rows it had not seen. There is nothing here to explain."
                : "The search found no group with clearly higher error than the rest. There is nothing here to explain."}</p>
              <p>This does not prove the model is fair to every group. A small or subtle failure can go unnoticed, and more labelled rows make the search sharper.</p>
            </Notice>
            {d.discovery.findings.length > 0 && <SliceTable discovery={d.discovery} />}
          </div>
        </Section>
      )}
      {d.status === "completed" && d.conclusion && (
        <>
          <Verdict d={d} c={d.conclusion} root={root} />
          <Evidence d={d} c={d.conclusion} root={root} />
        </>
      )}
      {d.discovery && chosen && d.slice_index !== null && <SliceSummary d={d} discovery={d.discovery} />}
      {d.status === "completed" && <LineageSection pid={pid} d={d} current={d.id} />}
    </>
  );
}

export function LineageSection({ pid, d, current }: { pid: string; d: InvestigationDetail; current: string }) {
  const models = useModels(pid), datasets = useDatasets(pid), repairs = useRepairs(d.id);
  const error = models.error ?? datasets.error ?? repairs.error;
  const ready = models.data && datasets.data && repairs.data;
  return (
    <Section title="Lineage" note="What this result was made from, and what came of it. Select a box to open it.">
      {ready
        ? <Lineage {...investigationLineage({ root: `/projects/${pid}`, detail: d, models: models.data!, datasets: datasets.data!, repairs: repairs.data!, current })} />
        : error ? <ErrorNote error={error} retry={() => { void models.refetch(); void datasets.refetch(); void repairs.refetch(); }} /> : <Loading what="Loading lineage" />}
    </Section>
  );
}

function Export({ id }: { id: string }) {
  const [state, setState] = useState<{ busy?: string; error?: Error }>({});
  async function save(format: "markdown" | "json") {
    setState({ busy: format });
    try {
      await download(`/investigations/${id}/report?format=${format}`, `empirica-${id.slice(0, 8)}.${format === "json" ? "json" : "md"}`);
      setState({});
    } catch (error) { setState({ error: error as Error }); }
  }
  return (
    <>
      <Button busy={state.busy === "markdown"} onClick={() => save("markdown")}>Export report</Button>
      <Button busy={state.busy === "json"} onClick={() => save("json")}>Export JSON</Button>
      {state.error && <ErrorNote error={state.error} title="The export failed" />}
    </>
  );
}
