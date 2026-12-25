"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useRef, useState, type DragEvent } from "react";
import { Histogram, IntervalPlot, BarPlot } from "@/charts/plots";
import { Button, Confirm, Empty, ErrorNote, Facts, Field, Hash, LinkButton, Load, Loading, Notice, PageHead, Section, StatusMark, Time } from "@/components/ui";
import { COLUMN_TYPES, DATASET_KINDS } from "@/lib/dictionary";
import { bytes, compact, groupLabel, integer, percent, plural } from "@/lib/format";
import { checkFile, readHeader } from "@/lib/csv";
import type { ColumnProfile, Dataset, DatasetDetail, DatasetProfile } from "@/lib/payloads";
import { useCapabilities, useDataset, useDatasets, useSend } from "@/lib/queries";

export function DatasetList({ pid }: { pid: string }) {
  const datasets = useDatasets(pid);
  const root = `/projects/${pid}/datasets`;
  return (
    <>
      <PageHead title="Datasets" actions={<LinkButton kind="primary" href={`${root}/new`}>Upload dataset</LinkButton>}>
        CSV files, identified by their SHA-256. Uploading under an existing name adds a version; versions never change.
      </PageHead>
      <Section title="Files" note={datasets.data ? plural(datasets.data.length, "version") : undefined}>
        <Load query={datasets} what="Loading datasets">{(rows) => rows.length ? (
          <div className="scroll"><table>
            <thead><tr><th>Name</th><th>Status</th><th>Kind</th><th>Target</th><th className="num">Rows</th><th className="num">Columns</th><th className="num">Size</th><th>Uploaded</th></tr></thead>
            <tbody>{rows.map((d) => (
              <tr key={d.id}><th scope="row"><Link href={`${root}/${d.id}`}>{d.name}</Link> <span className="fine">v{d.version}</span>{d.error && <p className="fine cell-note">{d.error}</p>}</th>
                <td><StatusMark status={d.status} /></td><td>{DATASET_KINDS[d.kind]}</td><td>{d.target ?? <span className="quiet-text">None</span>}</td>
                <td className="num">{integer(d.n_rows)}</td><td className="num">{integer(d.n_columns)}</td><td className="num">{bytes(d.size_bytes)}</td><td className="nowrap"><Time iso={d.created_at} /></td></tr>
            ))}</tbody>
          </table></div>
        ) : (
          <Empty title="No datasets yet" action={<LinkButton kind="primary" href={`${root}/new`}>Upload dataset</LinkButton>}>
            <p>An investigation needs two: the data the model was trained on, and newer labelled data on which it does worse.</p>
          </Empty>
        )}</Load>
      </Section>
    </>
  );
}

export function DatasetUpload({ pid }: { pid: string }) {
  const router = useRouter();
  const capabilities = useCapabilities();
  const existing = useDatasets(pid);
  const picker = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [columns, setColumns] = useState<string[]>([]);
  const [problem, setProblem] = useState<string | null>(null);
  const [over, setOver] = useState(false);
  const [name, setName] = useState("");
  const [kind, setKind] = useState<"tabular" | "timeseries">("tabular");
  const [target, setTarget] = useState("");
  const [time, setTime] = useState("");
  const [value, setValue] = useState("");
  const limit = capabilities.data?.limits.max_upload_mb ?? null;

  const upload = useSend<void, Dataset>(() => {
    const form = new FormData();
    form.set("name", name.trim());
    form.set("kind", kind);
    if (kind === "tabular" && target) form.set("target", target);
    if (kind === "timeseries") { form.set("time_column", time); form.set("value_column", value); }
    form.set("file", file!);
    return { path: `/projects/${pid}/datasets`, form };
  }, (d) => router.push(`/projects/${pid}/datasets/${d.id}`));

  async function choose(next: File | undefined) {
    if (!next) return;
    upload.reset();
    setTarget(""); setTime(""); setValue("");
    const wrong = checkFile(next, limit);
    if (wrong) { setProblem(wrong); setFile(null); setColumns([]); return; }
    const header = await readHeader(next);
    if ("problem" in header) { setProblem(header.problem); setFile(null); setColumns([]); return; }
    setProblem(null); setFile(next); setColumns(header.columns);
    if (!name) setName(next.name.replace(/\.csv$/i, "").slice(0, 120));
  }
  function drop(e: DragEvent) { e.preventDefault(); setOver(false); void choose(e.dataTransfer.files[0]); }

  const versions = existing.data?.filter((d) => d.name === name.trim()).length ?? 0;
  const ready = file && name.trim() && (kind === "tabular" || (time && value));
  const column = (label: string, value: string, set: (v: string) => void, none?: string, hint?: string) => (
    <Field label={label} hint={hint}>{(ids) => (
      <select {...ids} value={value} onChange={(e) => set(e.target.value)} disabled={!columns.length}>
        <option value="">{columns.length ? none ?? "Choose a column" : "Choose a file first"}</option>
        {columns.map((c) => <option key={c}>{c}</option>)}
      </select>
    )}</Field>
  );
  return (
    <>
      <PageHead title="Upload dataset" crumbs={[{ href: `/projects/${pid}/datasets`, label: "Datasets" }]} />
      <Section title="File" note={capabilities.data && `Up to ${integer(limit)} MB, ${integer(capabilities.data.limits.max_rows)} rows and ${integer(capabilities.data.limits.max_columns)} columns.`}>
        <div className={over ? "drop over" : "drop"} onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={drop}>
          <input ref={picker} id="file" type="file" accept=".csv,text/csv" className="sr" onChange={(e) => { void choose(e.target.files?.[0]); e.target.value = ""; }} />
          {file ? <p><b>{file.name}</b>, {bytes(file.size)}, {plural(columns.length, "column")}</p> : <p>Drop a CSV file here, or choose one. The first row must name the columns.</p>}
          <label htmlFor="file" className="button">{file ? "Choose another file" : "Choose a file"}</label>
        </div>
        {problem && <div className="spaced"><Notice tone="bad" title="This file cannot be uploaded"><p role="alert">{problem}</p></Notice></div>}
      </Section>
      <Section title="Description">
        <form className="form" onSubmit={(e) => { e.preventDefault(); if (ready) upload.mutate(); }}>
          <Field label="Name" hint={versions ? `This name exists. The upload becomes version ${versions + 1}.` : undefined}>{(ids) => <input {...ids} value={name} maxLength={120} required onChange={(e) => setName(e.target.value)} />}</Field>
          <fieldset><legend>Kind</legend><div className="choices">
            {(["tabular", "timeseries"] as const).map((k) => (
              <label key={k} className="choice"><input type="radio" name="kind" checked={kind === k} onChange={() => setKind(k)} /><span>{DATASET_KINDS[k]}<small>{k === "tabular" ? "One row per case" : "One row per period, no gaps"}</small></span></label>
            ))}
          </div></fieldset>
          {kind === "tabular"
            ? column("Target column", target, setTarget, "No target", "The outcome the model predicts. It must have exactly two values. Without it, no rates by group are shown.")
            : <div className="form-grid">{column("Time column", time, setTime, undefined, "ISO 8601 dates, such as 2026-01-31.")}{column("Value column", value, setValue, undefined, "The number to forecast.")}</div>}
          {upload.error && <ErrorNote error={upload.error} title="The upload failed" />}
          <div><Button type="submit" kind="primary" busy={upload.isPending || upload.isSuccess} disabled={!ready}>{upload.isPending ? "Uploading" : "Upload dataset"}</Button></div>
        </form>
      </Section>
    </>
  );
}

export function DatasetView({ pid, id }: { pid: string; id: string }) {
  const dataset = useDataset(id);
  const all = useDatasets(pid);
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const root = `/projects/${pid}/datasets`;
  const remove = useSend(() => ({ path: `/datasets/${id}`, method: "DELETE" as const }), () => router.replace(root));
  return (
    <Load query={dataset} what="Loading dataset">{(d) => {
      const versions = all.data?.filter((x) => x.name === d.name) ?? [];
      return (
        <>
          <PageHead title={d.name} crumbs={[{ href: root, label: "Datasets" }]} status={<StatusMark status={d.status} />}
            actions={<Button kind="danger" onClick={() => setOpen(true)}>Delete</Button>}>
            {DATASET_KINDS[d.kind]}, version {d.version}. Uploaded <Time iso={d.created_at} />.
          </PageHead>
          <Confirm open={open} title={`Delete version ${d.version} of "${d.name}"?`} confirm="Delete dataset" busy={remove.isPending} error={remove.error} onConfirm={() => remove.mutate()} onClose={() => { setOpen(false); remove.reset(); }}>
            <p>Datasets used by a model, investigation or monitor cannot be deleted, because their provenance would break.</p>
          </Confirm>
          <Section title="Identity" note="The hash is the dataset's identity. The same file always has the same hash.">
            <div className="stack-lg">
              <Facts items={[["Rows", integer(d.n_rows)], ["Columns", integer(d.n_columns)], ["Size", bytes(d.size_bytes)], ["Target", d.target ?? "None"],
                ...(d.profile ? [["Repeated rows", integer(d.profile.duplicate_rows)] as [string, string]] : []),
                ...(d.profile?.target_rate != null ? [["Target rate", percent(d.profile.target_rate)] as [string, string]] : []),
                ["SHA-256", <Hash key="h" value={d.blob} label="SHA-256" />]]} />
              {versions.length > 1 && (
                <p>Versions: {versions.map((v, i) => <span key={v.id}>{i > 0 && ", "}{v.id === d.id ? <b>v{v.version} (this one)</b> : <Link href={`${root}/${v.id}`}>v{v.version}</Link>}</span>)}</p>
              )}
            </div>
          </Section>
          {d.status === "processing" && <Section title="Contents"><Loading what="Checking the file and computing its profile" /></Section>}
          {(d.status === "failed" || d.status === "cancelled") && (
            <Section title="Contents"><Notice tone="bad" title={d.status === "failed" ? "The file could not be used" : "Processing was cancelled"}><p>{d.error ?? "No reason was recorded."}</p><p>Correct the file and upload it again under the same name.</p><LinkButton href={`${root}/new`}>Upload a corrected file</LinkButton></Notice></Section>
          )}
          {d.profile && <Profile dataset={d} profile={d.profile} />}
        </>
      );
    }}</Load>
  );
}

function Profile({ dataset, profile }: { dataset: DatasetDetail; profile: DatasetProfile }) {
  const withRates = profile.columns.filter((c) => c.target_by_group?.length);
  const [selected, setSelected] = useState(withRates[0]?.name ?? "");
  const gaps = profile.columns.filter((c) => c.missing > 0).sort((a, b) => b.missing_rate - a.missing_rate);
  const chosen = withRates.find((c) => c.name === selected);
  const rates = withRates.flatMap((c) => c.target_by_group!.flatMap((g) => [g.low, g.high]));
  return (
    <>
      <Section title="Columns" note="Distribution of each column. Quantiles are the 5th, 50th and 95th percentiles.">
        <div className="scroll"><table className="columns-table">
          <thead><tr><th>Column</th><th>Type</th><th>Distribution</th><th className="num">Mean</th><th className="num">SD</th><th className="num">5%</th><th className="num">Median</th><th className="num">95%</th><th className="num">Missing</th><th className="num">Distinct</th></tr></thead>
          <tbody>{profile.columns.map((c) => (
            <tr key={c.name}>
              <th scope="row">{c.name}{c.name === dataset.target && <span className="fine"> target</span>}</th><td>{COLUMN_TYPES[c.type]}</td>
              <td className="dist"><Distribution column={c} rows={profile.rows} /></td>
              <td className="num">{compact(c.mean)}</td><td className="num">{compact(c.std)}</td>
              <td className="num">{compact(c.quantiles?.[1])}</td><td className="num">{compact(c.quantiles?.[3])}</td><td className="num">{compact(c.quantiles?.[5])}</td>
              <td className="num">{c.missing ? percent(c.missing_rate) : "0"}</td><td className="num">{integer(c.distinct)}</td>
            </tr>
          ))}</tbody>
        </table></div>
      </Section>
      <Section title="Missing values">
        {gaps.length ? <BarPlot caption="Share of rows with no value, by column" labelHead="Column" valueHead="Missing" max={1}
          rows={gaps.map((c) => ({ key: c.name, label: c.name, value: c.missing_rate, text: `${percent(c.missing_rate)} (${integer(c.missing)} rows)` }))} />
          : <p>No values are missing.</p>}
      </Section>
      {chosen && (
        <Section title="Target rate by group" note={<><p>Share of rows with the positive target value, in bands of one column.</p><p>Lines are 95% confidence intervals.</p></>}>
          <div className="stack">
            <div className="narrow"><Field label="Column">{(ids) => <select {...ids} value={selected} onChange={(e) => setSelected(e.target.value)}>{withRates.map((c) => <option key={c.name}>{c.name}</option>)}</select>}</Field></div>
            <IntervalPlot caption={`Target rate by ${chosen.name}`} labelHead={chosen.name} valueHead="Rate" domain={[Math.max(0, Math.min(...rates) - 0.02), Math.min(1, Math.max(...rates) + 0.02)]} format={(v) => percent(v, 0)}
              references={profile.target_rate === null ? [] : [{ value: profile.target_rate, label: `All rows ${percent(profile.target_rate)}` }]}
              extra={{ head: "95% interval, rows", cell: (r) => <span className="nowrap">{percent(r.low)} to {percent(r.high)}, {integer(r.n)}</span> }}
              rows={chosen.target_by_group!.map((g) => ({ key: g.group, label: groupLabel(g.group), value: g.rate, low: g.low, high: g.high, n: g.n, text: percent(g.rate) }))} />
          </div>
        </Section>
      )}
    </>
  );
}

function Distribution({ column, rows }: { column: ColumnProfile; rows: number }) {
  if (column.histogram) {
    const { edges, counts } = column.histogram;
    return <Histogram small height={52} edges={edges} above={counts} names={["rows"]} summary={`Histogram of ${column.name}, from ${compact(edges[0])} to ${compact(edges[edges.length - 1])}`} />;
  }
  if (column.top?.length) {
    return <span className="fine">{column.top.slice(0, 3).map((t) => `${t.value} ${percent(t.count / rows, 0)}`).join(", ")}{column.distinct > 3 ? ` and ${column.distinct - 3} more` : ""}</span>;
  }
  return <span className="quiet-text">{column.type === "text" ? "Not used by models" : "No values"}</span>;
}
