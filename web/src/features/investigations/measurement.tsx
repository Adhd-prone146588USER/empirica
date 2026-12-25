"use client";
import { useRef, useState } from "react";
import { Button, Confirm, ErrorNote, Notice, Section } from "@/components/ui";
import { download } from "@/lib/api";
import { checkFile, readHeader } from "@/lib/csv";
import { experimentName, MEASUREMENTS } from "@/lib/dictionary";
import { bytes, integer } from "@/lib/format";
import type { Measurement } from "@/lib/payloads";
import { useCapabilities, useSend } from "@/lib/queries";

export function MeasurementPanel({ m, error, target }: { m: Measurement; error: string | null; target?: string }) {
  const words = MEASUREMENTS[m.experiment] ?? { need: experimentName(m.experiment), why: "", how: "", file: "" };
  const capabilities = useCapabilities();
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [failed, setFailed] = useState<Error | null>(null);
  const [declining, setDeclining] = useState(false);
  const answer = useSend(() => { const form = new FormData(); form.set("file", file!); return { path: `/measurements/${m.id}/answer`, form }; });
  const decline = useSend(() => ({ path: `/measurements/${m.id}/decline` }));
  const demo = useSend(() => ({ path: `/measurements/${m.id}/demo-answer` }));
  const busy = answer.isPending || decline.isPending || demo.isPending;

  async function choose(next: File | undefined) {
    if (!next) return;
    const wrong = checkFile(next, capabilities.data?.limits.max_upload_mb ?? null);
    const header = wrong ? null : await readHeader(next);
    const issue = wrong ?? (header && "problem" in header ? header.problem : null)
      ?? (m.experiment !== "acquire_train" && header && "columns" in header && !header.columns.some((c) => c.endsWith("row_id")) ? "The file needs the row number column from the template." : null);
    setProblem(issue);
    setFile(issue ? null : next);
  }
  return (
    <Section title="Measurement needed" note="The investigation is paused until you answer. Nothing is lost if you leave.">
      <div className="stack-lg">
        {error && <Notice tone="bad" title="The last file was not accepted"><p role="alert">{error[0].toUpperCase() + error.slice(1)}</p><p>Correct the file and upload it again.</p></Notice>}
        <div className="request">
          <p className="request-need">{words.need}: <b>{integer(m.count)} rows</b></p>
          <p>{words.why}</p>
          <p>{words.how}</p>
        </div>
        <ol className="request-steps">
          <li>
            <p>Download the rows to measure. {words.file}{m.experiment === "audit_labels" && target ? ` The column is ${target}.` : ""}{m.experiment === "remeasure" && " Fill in every cell. Write MISSING where the source really has no value."}</p>
            <Button onClick={async () => { setFailed(null); try { await download(`/measurements/${m.id}/template.csv`, `${m.experiment}.csv`); } catch (e) { setFailed(e as Error); } }}>Download template</Button>
            {failed && <ErrorNote error={failed} title="The download failed" />}
          </li>
          <li>
            <p>Upload the completed file.{file && <> <b>{file.name}</b>, {bytes(file.size)}.</>}</p>
            <div className="row">
              <input ref={input} id="answer" type="file" accept=".csv,text/csv" className="sr" onChange={(e) => { void choose(e.target.files?.[0]); e.target.value = ""; }} />
              <label htmlFor="answer" className="button">{file ? "Choose another file" : "Choose completed file"}</label>
              <Button kind="primary" disabled={!file || busy} busy={answer.isPending} onClick={() => answer.mutate()}>Upload answer</Button>
            </div>
            {problem && <p className="field-error" role="alert">{problem}</p>}
            {answer.error && <ErrorNote error={answer.error} title="The upload failed" />}
          </li>
        </ol>
        {m.demo_available && (
          <Notice title="This is a demo project">
            <p>The data is synthetic, so the true answer is known. You can fill it in instead of measuring.</p>
            <Button kind="primary" busy={demo.isPending} disabled={busy} onClick={() => demo.mutate()}>Use the demo answer</Button>
            {demo.error && <ErrorNote error={demo.error} />}
          </Notice>
        )}
        <div className="stack">
          <p className="prose">If nobody can supply this, the investigation goes on without it. It may then be unable to tell some causes apart.</p>
          <Button onClick={() => setDeclining(true)} disabled={busy}>Nobody can supply this</Button>
          <Confirm open={declining} title="Go on without this measurement?" confirm="Go on without it" busy={decline.isPending} error={decline.error} onConfirm={() => decline.mutate()} onClose={() => setDeclining(false)}>
            <p>You cannot supply it later in this investigation. To use it, you would start a new one.</p>
          </Confirm>
        </div>
      </div>
    </Section>
  );
}
