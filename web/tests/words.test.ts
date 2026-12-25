import { describe, expect, it } from "vitest";
import { causeName, causeShort, CAUSES, experimentName, stageName, STATUS, VERDICTS, words } from "@/lib/dictionary";
import { bytes, compact, fixed, groupLabel, list, percent, points, probability, pValue, sliceText } from "@/lib/format";
import { checkFile, parseHeader } from "@/lib/csv";
import supported from "./fixtures/supported.json";
import abstained from "./fixtures/abstained.json";

describe("dictionary", () => {
  it("names every cause and test in real conclusions", () => {
    for (const { conclusion } of [supported, abstained]) {
      for (const c of conclusion.causes) expect(CAUSES[c.cause], c.cause).toBeDefined();
      for (const row of conclusion.landscape) expect(experimentName(row.experiment)).not.toMatch(/_|^Obs/);
      expect(VERDICTS[conclusion.verdict]).toBeDefined();
    }
  });
  it("joins the parts of a compound cause", () => {
    expect(causeName("training_label_corruption + under_representation")).toBe("Training labels are wrong, and too few training examples");
    expect(causeShort("concept_change + shortcut_dependence")).toBe("Changed relationship + shortcut");
  });
  it("falls back to readable words", () => {
    expect(causeName("something_new")).toBe("Something new");
    expect(words("a_b")).toBe("A b");
  });
  it("describes job stages", () => {
    expect(stageName("running audit_labels")).toBe("Running: label training rows again");
    expect(stageName(undefined)).toBe("Starting");
  });
  it("does not present an abstention as a failure", () => {
    expect(STATUS.no_failure_found.tone).not.toBe("bad");
    expect(STATUS.awaiting_measurement.tone).toBe("waiting");
  });
});

describe("format", () => {
  it("handles missing numbers", () => {
    for (const f of [fixed, percent, points, compact, pValue]) expect(f(null)).toBe("n/a");
    expect(percent(NaN)).toBe("n/a");
  });
  it("uses a real minus sign and never a negative zero", () => {
    expect(fixed(-1.5, 1)).toBe("\u22121.5");
    expect(fixed(-0.0001, 2)).toBe("0.00");
  });
  it("signs differences in points", () => {
    expect(points(0.123)).toBe("+12.3 pts");
    expect(points(-0.02)).toBe("\u22122.0 pts");
    expect(points(0.00001)).toBe("0.0 pts");
  });
  it("never claims certainty", () => {
    expect(probability(0.9999)).toBe("> 99%");
    expect(probability(0.0001)).toBe("< 1%");
    expect(probability(0.987)).toBe("99%");
  });
  it("keeps about three significant figures", () => {
    expect(compact(1234.5)).toBe("1,235");
    expect(compact(0.012345)).toBe("0.0123");
    expect(compact(0)).toBe("0");
  });
  it("formats the rest", () => {
    expect(pValue(1e-9)).toBe("< 0.001");
    expect(bytes(2048)).toBe("2.0 KB");
    expect(list(["a", "b", "c"], "or")).toBe("a, b or c");
    expect(sliceText("a <= 1 AND b > 2")).toBe("a \u2264 1 and b > 2");
    expect(groupLabel("(1.5, 2.25]")).toBe("1.5 to 2.25");
    expect(groupLabel("north")).toBe("north");
  });
});

describe("csv checks", () => {
  it("rejects other types, empty files and files over the limit", () => {
    expect(checkFile({ name: "a.xlsx", size: 9 }, 50)).toMatch(/csv/);
    expect(checkFile({ name: "a.csv", size: 0 }, 50)).toMatch(/empty/);
    expect(checkFile({ name: "a.csv", size: 51 * 1024 ** 2 }, 50)).toMatch(/limit is 50 MB/);
    expect(checkFile({ name: "A.CSV", size: 9 }, 50)).toBeNull();
  });
  it("reads quoted headers", () => {
    expect(parseHeader('a,"b, ""c""",d\r\n1,2,3')).toEqual(["a", 'b, "c"', "d"]);
  });
});
