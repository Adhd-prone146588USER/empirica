"use client";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { Button, Confirm, Empty, ErrorNote, Field, Load, Mark, Notice, PageHead, Section, Time } from "@/components/ui";
import { actionName, familyName, SUPPORT, words } from "@/lib/dictionary";
import { integer } from "@/lib/format";
import type { ApiKeyCreated, Audit } from "@/lib/payloads";
import { useAudit, useCapabilities, useKeys, useProject, useSend } from "@/lib/queries";

export function Settings({ pid }: { pid?: string }) {
  return (
    <>
      <PageHead title="Settings">API keys, the audit trail and this installation&apos;s capabilities belong to your account and apply to every project.</PageHead>
      <Section title="API keys" note="For scripts. A key can do everything you can do."><Keys /></Section>
      <Section title="What this installation supports" note="As reported by the server."><Support /></Section>
      <Section title="Audit trail" note="Your last 100 actions, newest first."><Trail /></Section>
      {pid && <Section title="Delete this project"><DeleteProject pid={pid} /></Section>}
    </>
  );
}

function Keys() {
  const keys = useKeys();
  const [name, setName] = useState("");
  const [created, setCreated] = useState<ApiKeyCreated | null>(null);
  const [copied, setCopied] = useState(false);
  const [revoking, setRevoking] = useState<{ id: string; name: string } | null>(null);
  const create = useSend<void, ApiKeyCreated>(() => ({ path: "/api-keys", json: { name } }), (k) => { setCreated(k); setCopied(false); setName(""); });
  const revoke = useSend<string>((id) => ({ path: `/api-keys/${id}`, method: "DELETE" }), () => setRevoking(null));
  return (
    <div className="stack-lg">
      {created && (
        <Notice tone="waiting" title={`Copy the key for "${created.name}" now. It is not shown again.`}>
          <p><code className="token">{created.token}</code></p>
          <div className="row">
            <Button onClick={async () => { try { await navigator.clipboard.writeText(created.token); setCopied(true); } catch { setCopied(false); } }}>{copied ? "Copied" : "Copy key"}</Button>
            <Button kind="text" onClick={() => setCreated(null)}>I have stored it</Button>
          </div>
        </Notice>
      )}
      <Load query={keys} what="Loading keys">{(rows) => rows.length ? (
        <div className="scroll"><table>
          <thead><tr><th>Name</th><th>Begins with</th><th>Created</th><th>Last used</th><th>State</th></tr></thead>
          <tbody>{rows.map((k) => (
            <tr key={k.id}>
              <th scope="row">{k.name}</th><td><code>{k.prefix}</code></td><td className="nowrap"><Time iso={k.created_at} /></td>
              <td className="nowrap">{k.last_used_at ? <Time iso={k.last_used_at} /> : "Never"}</td>
              <td>{k.revoked_at ? <Mark tone="quiet">Revoked</Mark> : <Button kind="danger" aria-label={`Revoke ${k.name}`} onClick={() => setRevoking(k)}>Revoke</Button>}</td>
            </tr>
          ))}</tbody>
        </table></div>
      ) : <Empty title="No API keys">Create one to call the API from a script. Send it as a bearer token.</Empty>}</Load>
      <form className="form" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
        <Field label="Name for a new key" hint="Say where it will be used.">{(ids) => <input {...ids} value={name} maxLength={120} required onChange={(e) => setName(e.target.value)} />}</Field>
        {create.error && <ErrorNote error={create.error} />}
        <div><Button type="submit" busy={create.isPending} disabled={!name.trim()}>Create key</Button></div>
      </form>
      <Confirm open={revoking !== null} title={`Revoke "${revoking?.name ?? ""}"?`} confirm="Revoke key" busy={revoke.isPending} error={revoke.error}
        onConfirm={() => revoking && revoke.mutate(revoking.id)} onClose={() => setRevoking(null)}>
        <p>Scripts using this key stop working at once. This cannot be undone.</p>
      </Confirm>
    </div>
  );
}

const Yes = ({ on }: { on: boolean }) => <Mark tone={on ? "good" : "quiet"}>{on ? "Yes" : "No"}</Mark>;

function Support() {
  const capabilities = useCapabilities();
  return (
    <Load query={capabilities}>{(c) => (
      <div className="stack-lg">
        <div className="scroll"><table>
          <thead><tr><th>Kind of model</th><th>Support</th><th>Find failures</th><th>Test causes</th><th>Repair</th><th>Monitor</th><th>Note</th></tr></thead>
          <tbody>{c.modalities.map((m) => (
            <tr key={m.modality}><th scope="row">{m.modality}</th><td>{SUPPORT[m.support] ?? words(m.support)}</td>
              <td><Yes on={m.discover} /></td><td><Yes on={m.diagnose} /></td><td><Yes on={m.repair} /></td><td><Yes on={m.monitor} /></td><td className="wide-cell">{m.note}</td></tr>
          ))}</tbody>
        </table></div>
        <div className="lines"><dl className="facts">
          <div><dt>Version</dt><dd>{c.version}</dd></div>
          <div><dt>Model families</dt><dd>{Object.entries(c.model_families).map(([f, on]) => `${familyName(f)}${on ? "" : " (not installed)"}`).join(", ")}</dd></div>
          <div><dt>Largest file</dt><dd>{integer(c.limits.max_upload_mb)} MB, {integer(c.limits.max_rows)} rows, {integer(c.limits.max_columns)} columns</dd></div>
          <div><dt>Jobs at once</dt><dd>{integer(c.limits.max_active_jobs)} per person</dd></div>
        </dl></div>
      </div>
    )}</Load>
  );
}

function detailText(detail: Audit["detail"]): string {
  return Object.entries(detail).filter(([, v]) => v !== null && v !== "" && !(Array.isArray(v) && !v.length))
    .map(([k, v]) => `${words(k).toLowerCase()} ${typeof v === "string" && /^[0-9a-f]{32,}$/.test(v) ? v.slice(0, 10) : typeof v === "object" ? JSON.stringify(v) : String(v)}`).join(", ");
}

function Trail() {
  const audit = useAudit();
  return (
    <Load query={audit}>{(rows) => (
      <div className="scroll tall"><table>
        <thead><tr><th>When</th><th>Action</th><th>Subject</th><th>Detail</th></tr></thead>
        <tbody>{rows.map((a) => (
          <tr key={a.id}><td className="nowrap"><Time iso={a.created_at} /></td><th scope="row">{actionName(a.action)}</th>
            <td><code title={a.subject}>{/^[0-9a-f]{32}$/.test(a.subject) ? a.subject.slice(0, 10) : a.subject}</code></td><td className="wide-cell fine">{detailText(a.detail)}</td></tr>
        ))}</tbody>
      </table></div>
    )}</Load>
  );
}

function DeleteProject({ pid }: { pid: string }) {
  const [open, setOpen] = useState(false);
  const project = useProject(pid);
  const router = useRouter();
  const remove = useSend(() => ({ path: `/projects/${pid}`, method: "DELETE" as const }), () => router.replace("/"));
  return (
    <div className="stack prose">
      <p>Deletes every dataset, model, investigation and monitor in this project.</p>
      <Button kind="danger" onClick={() => setOpen(true)}>Delete project</Button>
      <Confirm open={open} title={`Delete "${project.data?.name ?? "this project"}"?`} confirm="Delete project" busy={remove.isPending} error={remove.error}
        onConfirm={() => remove.mutate()} onClose={() => setOpen(false)}>
        <p>Everything in it is removed, including the experiment ledger. This cannot be undone.</p>
      </Confirm>
    </div>
  );
}
