import { describe, expect, it } from "vitest";
import { edgePath, extent, layoutGraph, nearestIndex, position, spreadLabels } from "@/charts/geometry";
import { causeColor, causeShape } from "@/charts/marks";
import { CAUSE_ORDER } from "@/lib/dictionary";
import { attemptLevel, beliefSteps, causesIn, explainReason, formatOutcome, fromModelScale, interpret, landscapeColumn, whyRejected } from "@/lib/evidence";
import { investigationLineage } from "@/lib/lineage";
import type { InvestigationDetail } from "@/lib/payloads";
import supportedJson from "./fixtures/supported.json";
import abstainedJson from "./fixtures/abstained.json";

const supported = supportedJson as unknown as InvestigationDetail;
const abstained = abstainedJson as unknown as InvestigationDetail;

describe("geometry", () => {
  it("places values in percent and clamps them", () => {
    expect(position(5, [0, 10])).toBe(50);
    expect(position(99, [0, 10])).toBe(100);
    expect(position(1, [1, 1])).toBe(50);
  });
  it("keeps included bounds hard and pads the others", () => {
    expect(extent([2, 4], [0], 0.1)).toEqual([0, 4.4]);
    expect(extent([])).toEqual([0, 1]);
    expect(extent([3, 3])).toEqual([2.5, 3.5]);
  });
  it("finds the nearest point", () => {
    expect(nearestIndex([0, 1, 5], 3.5)).toBe(2);
    expect(nearestIndex([], 1)).toBe(-1);
  });
  it("separates labels without reordering or leaving the plot", () => {
    const out = spreadLabels([50, 51, 52], 10, 0, 60);
    expect(out[1] - out[0]).toBeGreaterThanOrEqual(10);
    expect(out[2] - out[1]).toBeGreaterThanOrEqual(10);
    expect(Math.max(...out)).toBeLessThanOrEqual(60);
  });
  it("lays a graph out in centred columns", () => {
    const n = (id: string, column: number) => ({ id, column, kind: "", label: id, detail: "" });
    const g = layoutGraph([n("a", 0), n("b", 0), n("c", 1)], { width: 100, height: 40, gapX: 20, gapY: 10 });
    expect([g.width, g.height]).toEqual([220, 90]);
    expect(g.nodes.find((x) => x.id === "c")).toMatchObject({ x: 120, y: 25 });
    expect(edgePath({ x: 0, y: 0 }, { x: 10, y: 4 })).toBe("M0,0C5,0 5,4 10,4");
  });
});

describe("evidence", () => {
  it("undoes the arcsine scale for rates only", () => {
    expect(fromModelScale("audit_labels", Math.asin(Math.sqrt(2 / 3)))).toBeCloseTo(2 / 3);
    expect(fromModelScale("refit_deploy", 0.25)).toBe(0.25);
    expect(fromModelScale("audit_labels", -0.1)).toBe(0);
  });
  it("shows the observed value on the same scale as the experiment record", () => {
    const row = supported.conclusion!.landscape.find((r) => r.experiment === "audit_labels")!;
    const column = landscapeColumn(row);
    expect(column.observed).toBeCloseTo(supported.experiments[0].record.outcome!, 6);
    expect(formatOutcome("audit_labels", column.observed)).toBe("66.7%");
    const cell = (c: string) => column.cells.find((x) => x.cause === c)!;
    expect(cell("training_label_corruption").distance).toBeLessThan(2);
    expect(cell("concept_change").distance).toBeGreaterThan(5);
  });
  it("builds one belief step before the first experiment and one after each", () => {
    const steps = beliefSteps(abstained.experiments.map((e) => e.record));
    expect(steps).toHaveLength(abstained.experiments.length + 1);
    expect(steps[0].experiment).toBeNull();
    expect(causesIn(steps)).toEqual(CAUSE_ORDER);
  });
  it("says what moved, and says so when nothing did", () => {
    const record = supported.experiments[0].record;
    expect(interpret(record)).toBe("The probability that training labels are wrong rose from 31% to 99%. The probability that the relationship has changed fell from 39% to < 1%.");
    expect(interpret({ ...record, posterior_after: record.posterior_before })).toMatch(/barely moved/);
    expect(interpret({ ...record, status: "failed", outcome: null, interpretation: "ValueError: x" })).toMatch(/did not finish/);
  });
  it("explains a rejection by the worst misses", () => {
    const misses = whyRejected("concept_change", supported.conclusion!);
    expect(misses[0].experiment).toBe("audit_labels");
  });
  it("shares the error budget between attempts", () => {
    expect(attemptLevel(1)).toBeCloseTo(0.025);
    expect(attemptLevel(2)).toBeCloseTo(0.05 / 6);
    expect(Array.from({ length: 500 }, (_, k) => attemptLevel(k + 1)).reduce((a, b) => a + b)).toBeLessThan(0.05);
  });
  it("replaces group codes in verifier reasons", () => {
    expect(explainReason("error rose in: x0_low, outside_slice", { x0_low: "age, lower half", outside_slice: "Outside the slice" })).toBe("Error rose in: age, lower half, outside the slice");
  });
});

describe("marks", () => {
  it("gives every cause its own pair of colour and marker", () => {
    expect(new Set(CAUSE_ORDER.map((c) => causeColor(c) + causeShape(c))).size).toBe(CAUSE_ORDER.length);
  });
});

describe("lineage", () => {
  it("links every record that still exists and marks the current one", () => {
    const { nodes, edges } = investigationLineage({ root: "/p", detail: supported, models: [], datasets: [], repairs: [], current: supported.id });
    const ids = new Set(nodes.map((n) => n.id));
    expect(edges.every((e) => ids.has(e.from) && ids.has(e.to))).toBe(true);
    expect(nodes.filter((n) => n.current)).toHaveLength(1);
    expect(nodes.find((n) => n.id === supported.model_id)?.href).toBeUndefined();
    expect(nodes.find((n) => n.id === supported.experiments[0].id)?.href).toBe(`/p/experiments/${supported.experiments[0].id}`);
  });
});
