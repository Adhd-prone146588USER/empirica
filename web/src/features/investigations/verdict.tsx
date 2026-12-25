"use client";
import Link from "next/link";
import { Hash, LinkButton, Mark, Notice, Section } from "@/components/ui";
import { causeName, experimentName, VERDICTS } from "@/lib/dictionary";
import { list, probability } from "@/lib/format";
import type { Conclusion, InvestigationDetail } from "@/lib/payloads";

/** Bits below this are not worth anyone's effort. */
const USEFUL = 0.1;

export function Verdict({ d, c, root }: { d: InvestigationDetail; c: Conclusion; root: string }) {
  const words = VERDICTS[c.verdict] ?? { title: c.reason, settle: "" };
  const standing = c.causes.filter((x) => x.credible);
  const leading = c.causes.find((x) => x.cause === c.leading);
  return (
    <Section title="Verdict" note={<Budget c={c} />}>
      {c.supported ? (
        <div className="verdict supported">
          <Mark tone="good">{words.title}</Mark>
          <p className="verdict-claim">{causeName(c.leading)}</p>
          <p className="prose">{c.claim}</p>
          <p className="prose">Probability {probability(leading?.probability ?? 0)}, given the causes considered and the experiments run.</p>
          <div className="two">
            <div className="stack">
              <h3>This holds only if</h3>
              <ul className="bullets">
                <li>the real cause is one of those listed, alone or in a simulated pair;</li>
                <li>the simulations resemble this dataset closely enough;</li>
                <li>any measurement you supplied is right.</li>
              </ul>
              <p>It is evidence for one explanation over the others, not proof. In our tests with faults planted in real census records, 13 of 24 named causes were wrong or not justified. With generated data it was 1 of 56. Check the cause at its source before acting on it.</p>
            </div>
            <div className="stack">
              <h3>What to do</h3>
              <ul className="bullets">
                {c.advice.map((a) => <li key={a}>{a}</li>)}
                {c.relevant_repairs.length > 0
                  ? <li><Link href={`${root}/investigations/${d.id}/repairs`}>Compare the repairs</Link> that address this cause.</li>
                  : <li>No repair to the model addresses this cause. The fix lies upstream.</li>}
              </ul>
            </div>
          </div>
        </div>
      ) : (
        <div className="verdict open">
          <Mark tone="waiting">No single cause is supported</Mark>
          <p className="verdict-claim">{words.title}</p>
          <p className="prose">{words.settle}</p>
          <div className="two">
            <div className="stack">
              <h3>Still possible</h3>
              <ul className="ranked">{standing.map((x) => <li key={x.cause}><b>{probability(x.probability)}</b> <span>{causeName(x.cause)}<small>{x.claim}</small></span></li>)}</ul>
            </div>
            <div className="stack"><h3>What would settle it</h3><Settle d={d} c={c} root={root} /></div>
          </div>
        </div>
      )}
      {d.ledger_intact === false && <Notice tone="bad" title="The experiment ledger does not match its hashes"><p>A stored record was changed after it was written. Do not rely on this result.</p></Notice>}
    </Section>
  );
}

/** Tests that would settle it: named by the engine, or withheld and still informative. */
function openTests(c: Conclusion) {
  const names = new Set([...c.missing_tests.flatMap((t) => t.experiments), ...Object.keys(c.withheld_bits).filter((e) => c.withheld_bits[e] >= USEFUL)]);
  return [...names].map((name) => ({
    name, bits: c.withheld_bits[name] as number | undefined,
    rivals: c.missing_tests.filter((t) => t.experiments.includes(name)).map((t) => t.rival),
  })).sort((a, b) => (b.bits ?? 0) - (a.bits ?? 0));
}

function Settle({ d, c, root }: { d: InvestigationDetail; c: Conclusion; root: string }) {
  const tests = openTests(c);
  const again = `${root}/investigations/new?model=${d.model_id}&dataset=${d.deployment_dataset_id}`;
  const none = !tests.length;
  return (
    <>
      <ul className="bullets">
        {tests.map((t) => (
          <li key={t.name}><b>{experimentName(t.name)}</b>{t.bits !== undefined && ", which was not available here"}.
            {t.rivals.length > 0 && ` It separates "${causeName(c.leading)}" from ${list(t.rivals.map((r) => `"${causeName(r)}"`), "and")}.`}
            {t.bits !== undefined && ` Expected information: ${t.bits.toFixed(2)} bits.`}</li>
        ))}
        {none && c.verdict.endsWith("budget_exhausted") && <li>A larger budget. About {c.remaining_bits.toFixed(2)} bits were still to be gained from experiments that cost too much.</li>}
        {none && c.verdict.endsWith("cause_fits") && <li>Examine rows in the slice by hand, and check how the feature {c.suspect_feature_name} is produced. Its link to the label changed most.</li>}
        {none && c.verdict.endsWith("available_experiments") && <li>No experiment offered here would. More labelled rows from the slice would make every test sharper.</li>}
      </ul>
      <LinkButton href={again}>Investigate again with other limits</LinkButton>
    </>
  );
}

function Budget({ c }: { c: Conclusion }) {
  const share = Math.min(1, c.spent / Math.max(c.budget, 1e-9));
  return (
    <>
      <p>Budget: {c.spent} of {c.budget} spent</p>
      <div className="meter" aria-hidden="true"><i style={{ width: `${100 * share}%` }} /></div>
      {c.stages > 1 && <p>No single cause fitted, so pairs of causes were simulated too.</p>}
    </>
  );
}

export function LedgerState({ d, c }: { d: InvestigationDetail; c: Conclusion }) {
  return d.ledger_intact
    ? <span><Mark tone="good">Intact</Mark> <Hash value={c.ledger_head} label="ledger head" /></span>
    : <Mark tone="bad">Does not match its hashes</Mark>;
}
