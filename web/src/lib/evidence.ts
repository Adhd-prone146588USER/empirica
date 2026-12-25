/** Pure functions that turn investigation records into what the workbench draws and says. */
import { CAUSE_ORDER, EXPERIMENTS, causeName, lowerFirst } from "./dictionary";
import { fixed, percent, points, probability } from "./format";
import type { Conclusion, ExperimentRecord, LandscapeRow } from "./payloads";

const scaleOf = (experiment: string) => EXPERIMENTS[experiment]?.scale ?? "raw";

/** Rates are modelled as arcsin(sqrt(rate)). Undo that for display. */
export function fromModelScale(experiment: string, value: number): number {
  if (scaleOf(experiment) !== "rate") return value;
  return Math.sin(Math.min(Math.max(value, 0), Math.PI / 2)) ** 2;
}

export function formatOutcome(experiment: string, value: number | null | undefined): string {
  if (value == null) return "n/a";
  const scale = scaleOf(experiment);
  if (scale === "rate" || experiment === "obs_deploy_error") return percent(value);
  return scale === "reduction" ? points(value).replace("+", "") : fixed(value, 2);
}

export interface LandscapeCell {
  cause: string; mean: number; low: number; high: number;
  /** Distance from prediction to observation in predicted standard deviations. */
  distance: number | null;
}
export interface LandscapeColumn {
  experiment: string; observed: number | null; domain: [number, number]; cells: LandscapeCell[];
}

/** Predictions within this many standard deviations are called consistent. */
export const CONSISTENT = 2;

export function landscapeColumn(row: LandscapeRow): LandscapeColumn {
  const show = (v: number) => fromModelScale(row.experiment, v);
  const cells = row.predictions.map((p) => ({
    cause: p.cause, mean: show(p.mean), low: show(p.mean - p.sd), high: show(p.mean + p.sd),
    distance: row.observed == null || p.sd <= 0 ? null : Math.abs(row.observed - p.mean) / p.sd,
  }));
  const observed = row.observed == null ? null : show(row.observed);
  const values = [...cells.flatMap((c) => [c.low, c.high]), ...(observed == null ? [] : [observed])];
  const low = Math.min(...values), high = Math.max(...values);
  const pad = (high - low || 1) * 0.08;
  // A rate cannot leave the range from 0 to 1, so neither does its axis.
  const rate = scaleOf(row.experiment) === "rate" || row.experiment === "obs_deploy_error";
  const domain: [number, number] = rate ? [Math.max(0, low - pad), Math.min(1, high + pad)] : [low - pad, high + pad];
  return { experiment: row.experiment, observed, domain, cells };
}

export interface BeliefStep { label: string; experiment: string | null; posterior: Record<string, number> }

/** Belief before any experiment and after each one, in the order they ran. */
export function beliefSteps(records: ExperimentRecord[]): BeliefStep[] {
  const done = records.filter((r) => r.status === "completed");
  if (!done.length) return [];
  return [
    { label: "Before", experiment: null, posterior: done[0].posterior_before },
    ...done.map((r) => ({
      label: EXPERIMENTS[r.experiment]?.short ?? r.experiment, experiment: r.experiment,
      posterior: r.posterior_after,
    })),
  ];
}

/** Every cause that ever appears, listed causes first in their fixed order. */
export function causesIn(steps: BeliefStep[]): string[] {
  const seen = new Set(steps.flatMap((s) => Object.keys(s.posterior)));
  const compounds = [...seen].filter((c) => !CAUSE_ORDER.includes(c)).sort();
  return [...CAUSE_ORDER.filter((c) => seen.has(c)), ...compounds];
}

/** One sentence per experiment, from its numbers only. */
export function interpret(r: ExperimentRecord): string {
  if (r.status !== "completed" || r.outcome == null) {
    return `This experiment did not finish: ${r.interpretation}`;
  }
  const causes = Object.keys(r.posterior_after);
  const change = (c: string) => r.posterior_after[c] - (r.posterior_before[c] ?? 0);
  const up = causes.reduce((a, b) => (change(b) > change(a) ? b : a));
  const down = causes.reduce((a, b) => (change(b) < change(a) ? b : a));
  if (Math.max(change(up), -change(down)) < 0.02) {
    return "The result barely moved the probabilities: every cause still standing predicted something close to it.";
  }
  const move = (c: string) =>
    `from ${probability(r.posterior_before[c] ?? 0)} to ${probability(r.posterior_after[c])}`;
  return `The probability that ${clause(up)} rose ${move(up)}. The probability that ${clause(down)} fell ${move(down)}.`;
}

function clause(cause: string): string {
  return cause === "none_of_the_above"
    ? "none of the listed causes applies"
    : cause === "under_representation"
      ? "there were too few training examples"
      : lowerFirst(causeName(cause));
}

/** Why a rejected cause was rejected: the experiments whose result it predicted worst. */
export function whyRejected(cause: string, conclusion: Conclusion): LandscapeMiss[] {
  return conclusion.landscape
    .filter((row) => row.observed != null)
    .map((row) => {
      const column = landscapeColumn(row);
      const cell = column.cells.find((c) => c.cause === cause);
      return cell && cell.distance != null && column.observed != null
        ? { experiment: row.experiment, predicted: cell.mean, observed: column.observed, distance: cell.distance }
        : null;
    })
    .filter((m): m is LandscapeMiss => m !== null && m.distance > CONSISTENT)
    .sort((a, b) => b.distance - a.distance)
    .slice(0, 2);
}
export interface LandscapeMiss { experiment: string; predicted: number; observed: number; distance: number }

/** Level of the k-th verification on the same data. The levels add up to 0.05. */
export const attemptLevel = (attempt: number) => 0.05 / (attempt * (attempt + 1));

export const HARM_MARGIN = 0.03;

/** Replace group codes in verifier reasons ("x0_low") by their labels. */
export function explainReason(reason: string, labels: Record<string, string>): string {
  const text = reason.replace(/\b(overall|outside_slice|target_slice|x\d+_(?:low|high))\b/g,
    (code) => (labels[code] ? lowerFirstUnlessColumn(code, labels[code]) : code));
  return text[0].toUpperCase() + text.slice(1);
}
const lowerFirstUnlessColumn = (code: string, label: string) =>
  code.startsWith("x") ? label : lowerFirst(label);
