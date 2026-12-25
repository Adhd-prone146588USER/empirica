"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { CalibrationChart, RocChart } from "@/charts/model-charts";
import { position } from "@/charts/geometry";
import { BarPlot } from "@/charts/plots";
import { Button, ErrorNote, LinkButton, Load, Loading, Mark, Notice, PageHead, Section, StatusMark } from "@/components/ui";
import { causeName, DECISIONS, REPAIR_CATEGORIES, repairName } from "@/lib/dictionary";
import { attemptLevel, explainReason, HARM_MARGIN } from "@/lib/evidence";
import { fixed, integer, list, percent, points } from "@/lib/format";
import { ranking, verification, type InvestigationDetail, type Model, type Repair, type RepairCandidate, type RepairVerification } from "@/lib/payloads";
import { useInvestigation, useRepairs, useSend } from "@/lib/queries";

export function RepairLab({ pid, id }: { pid: string; id: string }) {
  const detail = useInvestigation(id);
  return <Load query={detail} what="Loading investigation">{(d) => <Lab pid={pid} d={d} />}</Load>;
}

function Lab({ pid, d }: { pid: string; d: InvestigationDetail }) {
  const root = `/projects/${pid}`;
  const here = `${root}/investigations/${d.id}`;
  const repairs = useRepairs(d.status === "completed" ? d.id : null);
  const rank = useSend(() => ({ path: `/investigations/${d.id}/repairs/rank` }));
  const c = d.conclusion;
  return (
    <>
      <PageHead title="Repairs" crumbs={[{ href: `${root}/investigations`, label: "Investigations" }, { href: here, label: d.name }]}>
        Candidates are ranked on the data already used. One is then judged on rows that no earlier step has seen, and only an accepted repair can be adopted.
      </PageHead>
      {d.status !== "completed" || !c ? (
        <Section title="Not ready"><Notice><p>Repairs can be compared once the investigation has finished.</p><LinkButton href={here}>Back to the investigation</LinkButton></Notice></Section>
      ) : (
        <Load query={repairs}>{(rows) => {
          const ranked = rows.find((r) => r.attempt === 0);
          const attempts = rows.filter((r) => r.attempt > 0);
          const candidates = ranked ? ranking(ranked)?.candidates : undefined;
          return (
            <>
              <Section title="Diagnosis">
                <p className="prose">{c.supported
                  ? <>Supported cause: <b>{causeName(c.leading)}</b>. {c.relevant_repairs.length ? "Repairs marked as relevant address it." : "No repair to the model addresses it. The fix lies upstream of the model, but you can still estimate the others."}</>
                  : <>No single cause is supported. Still possible: {list(c.causes.filter((x) => x.credible).map((x) => causeName(x.cause).toLowerCase()), "or")}. Repairs marked as relevant address at least one of these.</>}</p>
              </Section>
              <Section title="Candidates" note={<><p>Estimated by cross-fitting on the rows used in the investigation.</p><p>These numbers rank the repairs. They never decide.</p></>}>
                <div className="stack">
                  {!ranked && <><p className="prose">Every repair is built and its effect on the slice and on all other rows is estimated. This retrains the model several times.</p><Button kind="primary" busy={rank.isPending} onClick={() => rank.mutate()}>Rank the repairs</Button></>}
                  {ranked?.status === "processing" && <Loading what="Building and estimating every repair" />}
                  {ranked && (ranked.status === "failed" || ranked.status === "cancelled") && <Notice tone="bad" title="The ranking did not finish"><p>{ranked.error ?? "It was cancelled."}</p><Button busy={rank.isPending} onClick={() => rank.mutate()}>Rank again</Button></Notice>}
                  {rank.error && <ErrorNote error={rank.error} />}
                  {candidates && <Candidates investigation={d.id} candidates={candidates} attempts={attempts} next={d.next_trial} />}
                </div>
              </Section>
              {[...attempts].reverse().map((r) => <Attempt key={r.id} r={r} root={root} />)}
            </>
          );
        }}</Load>
      )}
    </>
  );
}

function Candidates({ investigation, candidates, attempts, next }: { investigation: string; candidates: RepairCandidate[]; attempts: Repair[]; next: number }) {
  const verify = useSend<string, Repair>((repair) => ({ path: `/investigations/${investigation}/repairs`, json: { repair } }));
  const running = attempts.some((r) => r.status === "processing");
  const domain: [number, number] = [Math.min(-0.02, ...candidates.map((c) => c.slice_gain_low)), Math.max(0.02, ...candidates.map((c) => c.slice_gain)) * 1.05];
  return (
    <>
      <div className="scroll"><table className="plot-table candidates">
        <caption className="sr">Repairs in order of estimated gain</caption>
        <thead><tr><th>Repair</th><th>Diagnosis</th><th className="plot-head">Fall in slice error</th><th className="num">Estimate, lower bound</th><th className="num">Change outside</th><th><span className="sr">Action</span></th></tr></thead>
        <tbody>{candidates.map((c) => {
          const tried = attempts.find((r) => r.name === c.repair && (r.status === "ready" || r.status === "processing"));
          return (
            <tr key={c.repair}>
              <th scope="row">{repairName(c.repair)}<p className="fine cell-note">{c.description} {REPAIR_CATEGORIES[c.category]}.</p></th>
              <td>{c.relevant ? <Mark tone="good">Relevant</Mark> : <Mark tone="quiet">Not indicated</Mark>}</td>
              <td className="plot"><svg aria-hidden="true">
                <line className="reference" x1={`${position(0, domain)}%`} x2={`${position(0, domain)}%`} y1="0" y2="100%" />
                <line className="interval" x1={`${position(c.slice_gain_low, domain)}%`} x2={`${position(c.slice_gain, domain)}%`} y1="50%" y2="50%" />
                <circle className="dot" cx={`${position(c.slice_gain, domain)}%`} cy="50%" r="4.5" />
              </svg></td>
              <td className="num">{points(c.slice_gain)}, {points(c.slice_gain_low)}</td>
              <td className="num">{points(c.outside_change)}</td>
              <td>{tried ? <a href={`#attempt-${tried.attempt}`}>Attempt {tried.attempt}</a>
                : <Button busy={verify.isPending && verify.variables === c.repair} disabled={verify.isPending || running} onClick={() => verify.mutate(c.repair)}>Verify<span className="sr"> {repairName(c.repair)}</span></Button>}</td>
            </tr>
          );
        })}</tbody>
      </table></div>
      {verify.error && <ErrorNote error={verify.error} />}
      <div className="prose stack">
        <p>{next === 1 ? "The first verification" : `The next verification will be number ${next} on these rows and`} is tested at level {fixed(attemptLevel(next), 4)}. Trying many repairs on the same rows makes a lucky pass more likely, so each attempt must clear a stricter test than the last. All verifications on this deployment file count, also from your other investigations. Together they stay within 0.05.</p>
        <details className="more"><summary>Levels of the first five verifications</summary>
          <table className="narrow"><thead><tr><th>Verification</th><th className="num">Level</th></tr></thead><tbody>{[1, 2, 3, 4, 5].map((k) => <tr key={k}><th scope="row">{k}{k === next && " (next)"}</th><td className="num">{fixed(attemptLevel(k), 4)}</td></tr>)}</tbody></table>
        </details>
      </div>
    </>
  );
}

function Attempt({ r, root }: { r: Repair; root: string }) {
  const v = verification(r);
  return (
    <Section id={`attempt-${r.attempt}`} title={`Attempt ${r.attempt}: ${repairName(r.name).toLowerCase()}`}
      note={v ? <p>Tested at level {fixed(v.alpha, 4)} on rows no earlier step had seen.</p> : <StatusMark status={r.status} />}>
      {r.status === "processing" && <Loading what="Building the repair and testing it on untouched rows" />}
      {(r.status === "failed" || r.status === "cancelled") && <Notice tone="bad" title="The verification did not finish"><p>{r.error ?? "It was cancelled."}</p><p>You can verify this repair again from the list above.</p></Notice>}
      {v && <Verified r={r} v={v} root={root} />}
    </Section>
  );
}

const TONES = { accept: "good", reject: "bad", inconclusive: "waiting" } as const;

function Verified({ r, v, root }: { r: Repair; v: RepairVerification; root: string }) {
  const router = useRouter();
  const adopt = useSend<void, Model>(() => ({ path: `/repairs/${r.id}/adopt` }), (m) => router.push(`${root}/models/${m.id}`));
  const words = DECISIONS[v.decision];
  const labels = Object.fromEntries([v.target, ...v.groups].map((g) => [g.group, g.label]));
  return (
    <div className="stack-lg">
      <div className={`verdict ${v.decision}`}>
        <Mark tone={TONES[v.decision]}>{words.title}</Mark>
        <p className="verdict-claim">Error in the failing slice went from {percent(v.target.error_before)} to {percent(v.target.error_after)}</p>
        <p className="prose">{words.meaning}</p>
        {v.decision !== "accept" && <ul className="bullets">{v.reasons.map((x) => <li key={x}>{explainReason(x, labels)}.</li>)}</ul>}
        {v.decision === "accept" && (r.model_id
          ? <p>Adopted. <Link href={`${root}/models/${r.model_id}`}>Open the new model version</Link>.</p>
          : <><Button kind="primary" busy={adopt.isPending || adopt.isSuccess} onClick={() => adopt.mutate()}>Adopt as a new model version</Button>
            <p className="fine">Your existing model is kept. Adopting records the repair as the next version.</p></>)}
        {adopt.error && <ErrorNote error={adopt.error} />}
      </div>
      <Groups v={v} />
      <div className="stack">
        <h3>Whole-model checks</h3>
        <div className="scroll"><table>
          <thead><tr><th>Check</th><th className="num">Before</th><th className="num">After</th><th>Limit</th></tr></thead>
          <tbody>
            <tr><th scope="row">Calibration error</th><td className="num">{fixed(v.ece_before)}</td><td className="num">{fixed(v.ece_after)}</td><td>May rise by 0.02 at most</td></tr>
            <tr><th scope="row">Error when inputs are slightly noisy</th><td className="num">{percent(v.noisy_error_before)}</td><td className="num">{percent(v.noisy_error_after)}</td><td>May rise by 3 points at most</td></tr>
            <tr><th scope="row">Error in the worst group</th><td className="num">{percent(v.worst_group_before)}</td><td className="num">{percent(v.worst_group_after)}</td><td>Reported only</td></tr>
            <tr><th scope="row">ROC AUC</th><td className="num">{fixed(v.before.auc)}</td><td className="num">{fixed(v.after.auc)}</td><td>Reported only</td></tr>
          </tbody></table></div>
      </div>
      <details className="more"><summary>ROC and calibration curves before and after</summary><Curves v={v} /></details>
    </div>
  );
}

function Curves({ v }: { v: RepairVerification }) {
  const items = [{ id: "before", name: "Before", report: v.before }, { id: "after", name: "After", report: v.after }];
  return (
    <div className="stack-lg"><div className="two"><RocChart items={items} /><CalibrationChart items={items} /></div>
      <BarPlot caption="Error on all verification rows" labelHead="All verification rows" valueHead="Error" max={1} rows={items.map((i) => ({ key: i.id, label: i.name, value: i.report.error_rate, text: percent(i.report.error_rate) }))} /></div>
  );
}

function Groups({ v }: { v: RepairVerification }) {
  const [all, setAll] = useState(false);
  const fixedGroups = [v.target, ...v.groups.filter((g) => ["overall", "outside_slice"].includes(g.group))];
  const halves = v.groups.filter((g) => !["overall", "outside_slice"].includes(g.group)).sort((a, b) => b.high - a.high);
  const shown = [...fixedGroups, ...(all ? halves : halves.slice(0, 5))];
  const everything = [v.target, ...v.groups];
  const lowest = Math.min(-0.02, ...everything.map((g) => g.low)) * 1.05;
  // Leave room to the right of the margin for its label.
  const domain: [number, number] = [lowest, Math.max(HARM_MARGIN + 0.55 * (HARM_MARGIN - lowest), Math.max(...everything.map((g) => g.high)) * 1.05)];
  return (
    <div className="stack">
      <h3>Change in error, by group</h3>
      <p className="prose fine">Left of zero is better. The slice&apos;s upper bound must lie below zero. Every other group&apos;s upper bound must lie below the harm margin of {fixed(HARM_MARGIN, 2)}, or 3 points, allowing for the number of groups checked.</p>
      <div className="scroll"><table className="plot-table groups">
        <caption className="sr">Error before and after the repair in every audited group</caption>
        <thead><tr><th>Group</th><th className="num">Before</th><th className="num">After</th>
          <th className="plot-head"><span className="sr">Change with bounds</span><span className="plot-references" aria-hidden="true"><span className="to-left" style={{ left: `${position(0, domain)}%` }}>No change</span><span style={{ left: `${position(HARM_MARGIN, domain)}%` }}>Harm margin</span></span></th>
          <th className="num">Change</th><th className="num">Bounds</th><th className="num">Rows</th></tr></thead>
        <tbody>{shown.map((g) => {
          const past = g.group === "target_slice" ? g.high >= 0 : g.high > HARM_MARGIN;
          return (
            <tr key={g.group} className={g.group === "target_slice" ? "emphasis" : undefined}>
              <th scope="row">{g.label}{past && <span className="field-error"> {g.group === "target_slice" ? "Improvement not shown" : "Harm not excluded"}</span>}</th>
              <td className="num">{percent(g.error_before)}</td><td className="num">{percent(g.error_after)}</td>
              <td className="plot"><svg aria-hidden="true">
                <line className="reference" x1={`${position(0, domain)}%`} x2={`${position(0, domain)}%`} y1="0" y2="100%" />
                <line className="harm" x1={`${position(HARM_MARGIN, domain)}%`} x2={`${position(HARM_MARGIN, domain)}%`} y1="0" y2="100%" />
                <line className="interval" x1={`${position(g.low, domain)}%`} x2={`${position(g.high, domain)}%`} y1="50%" y2="50%" />
                <circle className="dot" cx={`${position(g.change, domain)}%`} cy="50%" r="4.5" />
              </svg></td>
              <td className="num">{points(g.change)}</td><td className="num">{points(g.low)} to {points(g.high)}</td><td className="num">{integer(g.n)}</td>
            </tr>
          );
        })}</tbody>
      </table></div>
      {halves.length > 5 && <Button kind="text" onClick={() => setAll(!all)}>{all ? "Show fewer groups" : `Show all ${v.groups.length + 1} groups`}</Button>}
    </div>
  );
}
