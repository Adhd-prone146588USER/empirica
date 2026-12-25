"use client";
import Link from "next/link";
import { useState } from "react";
import { position } from "@/charts/geometry";
import { Button, ErrorNote, Field, Load, Mark, Notice, Section } from "@/components/ui";
import { experimentName, MEASUREMENTS } from "@/lib/dictionary";
import { integer, percent, points, pValue, sliceText } from "@/lib/format";
import type { Discovery, InvestigationDetail, Model } from "@/lib/payloads";
import { useCapabilities, useSend } from "@/lib/queries";

export function SliceTable({ discovery, chosen, choose }: { discovery: Discovery; chosen?: number; choose?: (i: number) => void }) {
  const f = discovery.findings;
  const domain: [number, number] = [Math.min(0, ...f.map((x) => x.lift_low)), Math.max(0.05, ...f.map((x) => x.lift)) * 1.05];
  return (
    <div className="scroll">
      <table className="plot-table slices">
        <caption className="sr">Groups of rows where the model fails more than elsewhere</caption>
        <thead><tr>
          {choose && <th><span className="sr">Choose</span></th>}
          <th scope="col">Slice</th><th scope="col" className="num">Error</th><th className="plot-head" scope="col">Error above the rest</th><th scope="col" className="num">Points, lower bound</th>
          <th scope="col" className="num">Rows</th><th scope="col" className="num">Adjusted p</th><th scope="col">On fresh rows</th>
        </tr></thead>
        <tbody>{f.map((x, i) => (
          <tr key={x.description} className={i === chosen ? "emphasis" : undefined}>
            {choose && <td><input type="radio" name="slice" aria-label={`Choose: ${sliceText(x.description)}`} checked={i === chosen} disabled={!x.confirmed} onChange={() => choose(i)} /></td>}
            <th scope="row">{sliceText(x.description)}</th>
            <td className="num">{percent(x.error)}</td>
            <td className="plot"><svg aria-hidden="true">
              <line className="reference" x1={`${position(0, domain)}%`} x2={`${position(0, domain)}%`} y1="0" y2="100%" />
              <line className="interval" x1={`${position(x.lift_low, domain)}%`} x2={`${position(x.lift, domain)}%`} y1="50%" y2="50%" />
              <circle className="dot" cx={`${position(x.lift, domain)}%`} cy="50%" r="4.5" />
            </svg></td>
            <td className="num">{points(x.lift)}, {points(x.lift_low)}</td>
            <td className="num">{integer(x.n)}</td><td className="num">{pValue(x.p_adjusted)}</td>
            <td>{x.confirmed ? <Mark tone="good">Confirmed</Mark> : <Mark tone="quiet">Not confirmed</Mark>}</td>
          </tr>
        ))}</tbody>
      </table>
    </div>
  );
}

const PURCHASED = ["audit_labels", "remeasure", "acquire_train"] as const;

export function ChooseSlice({ d, discovery, model, root }: { d: InvestigationDetail; discovery: Discovery; model?: Model; root: string }) {
  const first = discovery.findings.findIndex((f) => f.confirmed);
  const [slice, setSlice] = useState(first);
  const [budget, setBudget] = useState("20");
  const [seed, setSeed] = useState("0");
  const [missing, setMissing] = useState<string[]>([]);
  const [history, setHistory] = useState(false);
  const capabilities = useCapabilities();
  const start = useSend(() => ({
    path: `/investigations/${d.id}/start`,
    json: { slice_index: slice, budget: Number(budget), unavailable: missing, use_history: history, seed: Number(seed) },
  }));
  const b = Number(budget), s = Number(seed);
  const badBudget = !budget.trim() || !(b >= 1 && b <= 100), badSeed = !Number.isInteger(s) || s < 0 || s > 1_000_000;
  const external = model?.kind === "predictions";
  const cost = (name: string) => capabilities.data?.experiments.find((e) => e.name === name)?.cost;
  return (
    <>
      <Section title="Failing slices" note={<><p>A slice is a group of rows defined by simple conditions.</p><p>Overall error is {percent(discovery.overall_error)}. The line ends at the lower 95% bound.</p></>}>
        <SliceTable discovery={discovery} chosen={external ? undefined : slice} choose={external ? undefined : setSlice} />
      </Section>
      {external ? (
        <Section title="Next step">
          <Notice title="Causes cannot be tested for this model">
            <p>Testing a cause means retraining the model on altered data. These predictions came from outside, so only the failing slices can be reported.</p>
            <p><Link href={`${root}/models/new`}>Register the model as a recipe</Link> to go further.</p>
          </Notice>
        </Section>
      ) : (
        <Section title="Test the causes" note="For the slice chosen above.">
          <form className="form" onSubmit={(e) => { e.preventDefault(); start.mutate(); }}>
            <div className="narrow"><Field label="Budget" hint="In units of roughly one model fit, from 1 to 100. Experiments that need people cost more." error={badBudget ? "Enter a number from 1 to 100." : null}>
              {(ids) => <input {...ids} inputMode="decimal" value={budget} onChange={(e) => setBudget(e.target.value)} />}
            </Field></div>
            <fieldset><legend>Which measurements can nobody supply?</legend>
              <p className="hint">The investigation may ask for one of these. Tick only what is truly impossible: without them some causes cannot be told apart.</p>
              {PURCHASED.map((p) => (
                <label key={p} className="choice"><input type="checkbox" checked={missing.includes(p)} onChange={(e) => setMissing(e.target.checked ? [...missing, p] : missing.filter((x) => x !== p))} />
                  <span>{MEASUREMENTS[p].need}<small>{experimentName(p)}{cost(p) !== undefined && `, costs ${cost(p)}`}</small></span></label>
              ))}
            </fieldset>
            <label className="choice"><input type="checkbox" checked={history} onChange={(e) => setHistory(e.target.checked)} />
              <span>Start from this project&apos;s history<small>Causes supported before in this project start slightly more likely. Experiments are still required to support any cause.</small></span></label>
            <details className="more"><summary>Random seed and experiment costs</summary>
              <div className="stack">
                <div className="narrow"><Field label="Random seed" hint="The same seed gives the same result." error={badSeed ? "Enter a whole number from 0 to 1,000,000." : null}>{(ids) => <input {...ids} inputMode="numeric" value={seed} onChange={(e) => setSeed(e.target.value)} />}</Field></div>
                <Load query={capabilities}>{(c) => (
                  <table><thead><tr><th>Experiment</th><th className="num">Cost</th></tr></thead><tbody>{c.experiments.map((e) => <tr key={e.name}><th scope="row">{experimentName(e.name)}</th><td className="num">{e.cost}</td></tr>)}</tbody></table>
                )}</Load>
              </div>
            </details>
            {start.error && <ErrorNote error={start.error} title="The investigation did not start" />}
            <div><Button type="submit" kind="primary" busy={start.isPending || start.isSuccess} disabled={slice < 0 || badBudget || badSeed}>Test the causes</Button></div>
          </form>
        </Section>
      )}
    </>
  );
}

export function SliceSummary({ d, discovery }: { d: InvestigationDetail; discovery: Discovery }) {
  const f = discovery.findings[d.slice_index!];
  return (
    <Section title="The failure" note="Measured on rows the search did not see.">
      <div className="stack">
        <p className="prose">Where {sliceText(f.description)}, the model is wrong on {percent(f.error)} of {integer(f.n)} rows. That is {points(f.lift).replace("+", "").replace(" pts", "")} points above the remaining rows, and at least {points(f.lift_low).replace("+", "").replace(" pts", "")} at the lower 95% bound.</p>
        <details className="more"><summary>All slices found</summary><SliceTable discovery={discovery} chosen={d.slice_index!} /></details>
      </div>
    </Section>
  );
}
