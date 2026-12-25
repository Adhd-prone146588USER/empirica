"use client";
import { useRouter, useSearchParams } from "next/navigation";
import { useState } from "react";
import { InvestigationTable } from "@/features/overview";
import { Button, Empty, ErrorNote, Field, LinkButton, Load, PageHead, Section } from "@/components/ui";
import { plural } from "@/lib/format";
import type { Investigation } from "@/lib/payloads";
import { useDatasets, useInvestigation, useInvestigations, useModels, useSend } from "@/lib/queries";
import { Workbench } from "./workbench";

export function InvestigationList({ pid }: { pid: string }) {
  const investigations = useInvestigations(pid);
  const root = `/projects/${pid}`;
  return (
    <>
      <PageHead title="Investigations" actions={<LinkButton kind="primary" href={`${root}/investigations/new`}>New investigation</LinkButton>}>
        Each one takes a model and a dataset on which it does worse, finds the failing group of rows, and tests why it fails.
      </PageHead>
      <Section title="In this project" note={investigations.data ? plural(investigations.data.length, "investigation") : undefined}>
        <Load query={investigations} what="Loading investigations">{(rows) => rows.length ? <InvestigationTable rows={rows} root={root} /> : (
          <Empty title="No investigations yet" action={<LinkButton kind="primary" href={`${root}/investigations/new`}>New investigation</LinkButton>}>
            <p>You need a trained model and labelled data from after it was trained.</p>
          </Empty>
        )}</Load>
      </Section>
    </>
  );
}

export function InvestigationNew({ pid }: { pid: string }) {
  const params = useSearchParams();
  const router = useRouter();
  const models = useModels(pid), datasets = useDatasets(pid);
  const [name, setName] = useState("");
  const [model, setModel] = useState(params.get("model") ?? "");
  const [dataset, setDataset] = useState(params.get("dataset") ?? "");
  const create = useSend<void, Investigation>(
    () => ({ path: `/projects/${pid}/investigations`, json: { name, model_id: model, deployment_dataset_id: dataset } }),
    (i) => router.push(`/projects/${pid}/investigations/${i.id}`),
  );
  const root = `/projects/${pid}`;
  return (
    <>
      <PageHead title="New investigation" crumbs={[{ href: `${root}/investigations`, label: "Investigations" }]}>
        The first step looks for groups of rows where the model fails more than elsewhere. You choose one before any cause is tested.
      </PageHead>
      <Section title="What to investigate">
        <Load query={models}>{(ms) => (
          <Load query={datasets}>{(ds) => {
            const usable = ms.filter((m) => m.status === "ready" && (m.kind === "recipe" || m.kind === "predictions"));
            const chosen = usable.find((m) => m.id === model);
            const tables = ds.filter((d) => d.status === "ready" && d.kind === "tabular");
            if (!usable.length) return <Empty title="No model is ready" action={<LinkButton href={`${root}/models/new`}>Register model</LinkButton>}><p>Register a model first. Repaired versions and forecasters cannot be investigated.</p></Empty>;
            return (
              <form className="form" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
                <Field label="Question" hint="For example: why does it fail on new customers?">{(ids) => <input {...ids} value={name} maxLength={120} required onChange={(e) => setName(e.target.value)} />}</Field>
                <Field label="Model" hint={chosen?.kind === "predictions" ? "External predictions support finding failing slices, but not testing causes." : undefined}>{(ids) => (
                  <select {...ids} value={model} required onChange={(e) => setModel(e.target.value)}><option value="">Choose a model</option>{usable.map((m) => <option key={m.id} value={m.id}>{m.name} v{m.version}</option>)}</select>
                )}</Field>
                <Field label="Deployment data" hint="Labelled rows the model meets in use, at least 300. Not its training data.">{(ids) => (
                  <select {...ids} value={dataset} required onChange={(e) => setDataset(e.target.value)}><option value="">Choose a dataset</option>{tables.map((d) => <option key={d.id} value={d.id} disabled={d.id === chosen?.training_dataset_id}>{d.name} v{d.version}{d.id === chosen?.training_dataset_id ? " (training data)" : ""}</option>)}</select>
                )}</Field>
                {create.error && <ErrorNote error={create.error} title="The investigation was not created" />}
                <div><Button type="submit" kind="primary" busy={create.isPending || create.isSuccess} disabled={!name.trim() || !chosen || !dataset || dataset === chosen.training_dataset_id}>Find failing slices</Button></div>
              </form>
            );
          }}</Load>
        )}</Load>
      </Section>
    </>
  );
}

export function InvestigationView({ pid, id }: { pid: string; id: string }) {
  const detail = useInvestigation(id);
  return <Load query={detail} what="Loading investigation">{(d) => <Workbench pid={pid} d={d} />}</Load>;
}
