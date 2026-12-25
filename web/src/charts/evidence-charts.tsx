"use client";
import type { CSSProperties } from "react";
import { causeName, causeShort, EXPERIMENTS, experimentName } from "@/lib/dictionary";
import { beliefSteps, causesIn, CONSISTENT, formatOutcome, landscapeColumn } from "@/lib/evidence";
import { probability } from "@/lib/format";
import type { Conclusion, ExperimentRecord, LandscapeRow } from "@/lib/payloads";
import { Figure } from "./figure";
import { position } from "./geometry";
import { Legend, LineChart } from "./line-chart";
import { causeColor, causeShape, Marker } from "./marks";

/** Belief in each cause before and after every experiment. */
export function BeliefTrajectory({ records, leading }: { records: ExperimentRecord[]; leading: string }) {
  const steps = beliefSteps(records);
  if (!steps.length) return <p>No experiment finished, so the probabilities never changed.</p>;
  const causes = causesIn(steps);
  const peak = (c: string) => Math.max(...steps.map((s) => s.posterior[c] ?? 0));
  const last = steps[steps.length - 1];
  const at = (c: string, i: number) => steps[i].posterior[c];
  return (
    <Figure title="Probability of each cause as experiments ran"
      note="Each step is one experiment. Probabilities are conditional on the listed causes."
      legend={<Legend items={causes.map((c) => ({ name: causeShort(c), color: causeColor(c), shape: causeShape(c) }))} />}
      table={{
        head: ["Cause", ...steps.map((s, i) => (i ? `${i}. ${s.label}` : s.label))],
        rows: causes.map((c) => [causeName(c), ...steps.map((s) => (s.posterior[c] === undefined ? "not yet considered" : probability(s.posterior[c])))]),
      }}>
      <LineChart
        summary={`${causeName(leading)} moved from ${probability(at(leading, 0) ?? 0)} to ${probability(last.posterior[leading] ?? 0)} over ${steps.length - 1} experiments.`}
        numbered x={[0, steps.length - 1]} y={[0, 1]} height={310}
        xLabel="Experiments in the order they ran" yLabel="Probability"
        xFormat={(v) => String(v)} yFormat={(v) => `${Math.round(v * 100)}%`}
        xTicks={steps.map((s, i) => ({ value: i, label: s.label }))}
        at={(x) => (x === 0 ? "Before any experiment" : `After ${experimentName(steps[x].experiment ?? "").toLowerCase()}`)}
        series={causes.map((c) => ({
          id: c, name: causeShort(c), color: causeColor(c), shape: causeShape(c), quiet: peak(c) < 0.1,
          endLabel: (last.posterior[c] ?? 0) >= 0.05 ? `${causeShort(c)} ${probability(last.posterior[c])}` : undefined,
          points: steps.flatMap((s, i) => (s.posterior[c] === undefined ? [] : [{ x: i, y: s.posterior[c] }])),
        }))}
      />
    </Figure>
  );
}

/**
 * What each explanation predicts against what was observed. Rows are causes, columns are tests.
 * The observed value is one unbroken line down the column, so a miss is visible at a glance.
 */
export function PredictionMatrix({ conclusion, rows, caption }: {
  conclusion: Conclusion; rows: LandscapeRow[]; caption: string;
}) {
  const columns = rows.map(landscapeColumn);
  const order = conclusion.causes.map((c) => c.cause).filter((c) => rows.some((r) => r.predictions.some((p) => p.cause === c)));
  const status = new Map(conclusion.causes.map((c) => [c.cause, c]));
  return (
    <div className="scroll">
      <table className="matrix" style={{ "--n": columns.length } as CSSProperties}>
        <caption className="sr">{caption}</caption>
        <thead>
          <tr>
            <td />
            {columns.map((c) => (
              <th key={c.experiment} scope="col">
                <span className="matrix-name">{experimentName(c.experiment)}</span>
                <span className="matrix-unit">{EXPERIMENTS[c.experiment]?.measures}</span>
                <span className="matrix-observed">
                  {c.observed !== null
                    ? <span className={position(c.observed, c.domain) > 50 ? "flag to-left" : "flag"} style={{ left: `${position(c.observed, c.domain)}%` }}><span className="flag-word">Observed </span>{formatOutcome(c.experiment, c.observed)}</span>
                    : <span className="flag none">Not run</span>}
                </span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {order.map((cause) => {
            const s = status.get(cause);
            const kind = conclusion.supported && cause === conclusion.leading ? "supported" : s?.rejected ? "rejected" : "";
            return (
              <tr key={cause} className={kind}>
                <th scope="row">
                  <span className="cause-name">{causeName(cause)}</span>
                  <span className="cause-p">{probability(s?.probability ?? 0)}{kind ? `, ${kind}` : ""}</span>
                </th>
                {columns.map((c) => {
                  const cell = c.cells.find((x) => x.cause === cause);
                  if (!cell) return <td key={c.experiment}>not simulated</td>;
                  const off = cell.distance !== null && cell.distance > CONSISTENT;
                  return (
                    <td key={c.experiment}>
                      <svg aria-hidden="true">
                        {c.observed !== null && <line className="observed" x1={`${position(c.observed, c.domain)}%`} x2={`${position(c.observed, c.domain)}%`} y1="0" y2="100%" />}
                        <line x1={`${position(cell.low, c.domain)}%`} x2={`${position(cell.high, c.domain)}%`} y1="20" y2="20" stroke={causeColor(cause)} strokeWidth={6} strokeLinecap="round" opacity={0.4} />
                        <svg x={`${position(cell.mean, c.domain)}%`} y="20" overflow="visible"><Marker shape={causeShape(cause)} x={0} y={0} color={causeColor(cause)} /></svg>
                      </svg>
                      <span className="sr">Predicted {formatOutcome(c.experiment, cell.mean)}, one standard deviation from {formatOutcome(c.experiment, cell.low)} to {formatOutcome(c.experiment, cell.high)}. </span>
                      {cell.distance !== null && <span className={off ? "distance off" : "distance"}>{off ? `misses by ${cell.distance.toFixed(1)} sd` : "consistent"}</span>}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
        <tfoot aria-hidden="true">
          <tr><td />{columns.map((c) => <td key={c.experiment}><span>{formatOutcome(c.experiment, c.domain[0])}</span><span>{formatOutcome(c.experiment, c.domain[1])}</span></td>)}</tr>
        </tfoot>
      </table>
    </div>
  );
}
