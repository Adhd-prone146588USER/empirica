"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { Button, Empty, ErrorNote, Field, Load, Mark, PageHead, Section } from "@/components/ui";
import { date, plural } from "@/lib/format";
import type { Project, ProjectSummary } from "@/lib/payloads";
import { useProjects, useSend } from "@/lib/queries";

export function Workspace() {
  const projects = useProjects();
  const router = useRouter();
  const demo = useSend<void, { project: Project }>(() => ({ path: "/demo" }), (d) => router.push(`/projects/${d.project.id}`));
  return (
    <>
      <PageHead title="Projects">A project holds the datasets, models, investigations and monitors for one question.</PageHead>
      <Load query={projects} what="Loading projects">{(rows) => (
        <>
          <Section title={rows.length ? "Your projects" : "Start here"} note={rows.length ? plural(rows.length, "project") : undefined}>
            {rows.length ? <ProjectTable rows={rows} /> : <FirstSteps />}
          </Section>
          <Section title="Try the demo" note="Generated data, not real loans.">
            <div className="stack prose">
              <p>The demo project holds synthetic loan data with one hidden fault, a trained model that fails on some new loans, and two later batches to monitor. You can run a whole investigation on it, including the measurement step.</p>
              <Button kind={rows.length ? "plain" : "primary"} busy={demo.isPending || demo.isSuccess} onClick={() => demo.mutate()}>Create demo project</Button>
              {demo.error && <ErrorNote error={demo.error} />}
            </div>
          </Section>
          <Section title="New project"><NewProject /></Section>
        </>
      )}</Load>
    </>
  );
}

function ProjectTable({ rows }: { rows: ProjectSummary[] }) {
  return (
    <div className="scroll">
      <table>
        <thead><tr><th>Project</th><th>Needs attention</th><th className="num">Datasets</th><th className="num">Models</th><th className="num">Investigations</th><th>Created</th></tr></thead>
        <tbody>{rows.map((p) => (
          <tr key={p.id}>
            <th scope="row"><Link href={`/projects/${p.id}`}>{p.name}</Link>{p.description && <p className="fine cell-note">{p.description}</p>}</th>
            <td>
              {p.open_measurements > 0 && <div><Mark tone="waiting">{plural(p.open_measurements, "measurement")} needed</Mark></div>}
              {p.open_alerts > 0 && <div><Mark tone="bad">{plural(p.open_alerts, "open alert")}</Mark></div>}
              {!p.open_measurements && !p.open_alerts && <span className="quiet-text">Nothing</span>}
            </td>
            <td className="num">{p.datasets}</td><td className="num">{p.models}</td><td className="num">{p.investigations}</td>
            <td className="nowrap">{date(p.created_at)}</td>
          </tr>
        ))}</tbody>
      </table>
    </div>
  );
}

function FirstSteps() {
  const steps = [
    ["Bring data.", "Upload the training data and the newer data on which the model does worse, as CSV files."],
    ["Describe the model.", "Pick a model family and settings to train here, or bring a column of predictions made elsewhere."],
    ["Find where it fails.", "Empirica searches for groups of rows with unusually high error and confirms them on rows the search did not use."],
    ["Test explanations.", "It simulates what each cause would look like in your data, then runs the experiments that separate them. It may ask you for a measurement."],
    ["Repair and watch.", "Candidate repairs are judged on untouched data. Later batches are checked for drift and rising error."],
  ];
  return (
    <Empty title="You have no projects yet. This is how an investigation goes.">
      <ol className="steps">{steps.map(([title, text]) => <li key={title}><b>{title}</b> {text}</li>)}</ol>
    </Empty>
  );
}

function NewProject() {
  const router = useRouter();
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const create = useSend<void, Project>(() => ({ path: "/projects", json: { name, description } }), (p) => router.push(`/projects/${p.id}`));
  return (
    <form className="form" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
      <Field label="Name">{(ids) => <input {...ids} value={name} maxLength={120} required onChange={(e) => setName(e.target.value)} />}</Field>
      <Field label="What do you want to find out?" hint="Optional.">{(ids) => <textarea {...ids} value={description} maxLength={2000} onChange={(e) => setDescription(e.target.value)} />}</Field>
      {create.error && <ErrorNote error={create.error} />}
      <div><Button type="submit" busy={create.isPending || create.isSuccess} disabled={!name.trim()}>Create project</Button></div>
    </form>
  );
}
