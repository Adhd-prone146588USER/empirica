"use client";
import { compact, fixed, integer, percent } from "@/lib/format";
import type { BacktestReport, ClassificationReport } from "@/lib/payloads";
import { Figure } from "./figure";
import { extent } from "./geometry";
import { Legend, LineChart, type Series } from "./line-chart";
import { seriesColor, seriesShape } from "./marks";
import { Histogram } from "./plots";

export interface NamedReport { id: string; name: string; report: ClassificationReport }
const pc = (v: number) => `${Math.round(100 * v)}%`;

export function RocChart({ items }: { items: NamedReport[] }) {
  const drawn = items.map((item, i) => ({ ...item, slot: i + 1 })).filter((i) => i.report.roc);
  if (!drawn.length) return <p>No ROC curve: this data holds only one class.</p>;
  const many = drawn.length > 1;
  return (
    <Figure title="ROC curve" note="True positives against false positives at every threshold. The dashed line is guessing."
      legend={many && <Legend items={drawn.map((d) => ({ name: d.name, color: seriesColor(d.slot), dash: d.slot % 2 === 0 }))} />}
      table={{
        head: ["Series", "Area under the curve", "True positive rate at 10% false positives"],
        rows: drawn.map((d) => [d.name, fixed(d.report.auc), percent(at(d.report.roc!, 0.1))]),
      }}>
      <LineChart square diagonal x={[0, 1]} y={[0, 1]} xLabel="False positive rate" yLabel="True positive rate" xFormat={pc} yFormat={pc}
        summary={drawn.map((d) => `${d.name}: area under the ROC curve ${fixed(d.report.auc)}`).join(". ")}
        at={(x) => `False positive rate ${percent(x)}`}
        series={drawn.map((d) => ({
          id: d.id, name: many ? d.name : "true positive rate", color: seriesColor(d.slot), dash: d.slot % 2 === 0,
          points: d.report.roc!.fpr.map((x, i) => ({ x, y: d.report.roc!.tpr[i] })),
        }))} />
    </Figure>
  );
}

/** Linear interpolation on a ROC curve. */
function at(roc: { fpr: number[]; tpr: number[] }, x: number): number {
  const i = roc.fpr.findIndex((f) => f >= x);
  if (i <= 0) return roc.tpr[0];
  const span = roc.fpr[i] - roc.fpr[i - 1] || 1;
  return roc.tpr[i - 1] + ((x - roc.fpr[i - 1]) / span) * (roc.tpr[i] - roc.tpr[i - 1]);
}

export function CalibrationChart({ items }: { items: NamedReport[] }) {
  const many = items.length > 1;
  const series: Series[] = items.map((d, i) => ({
    id: d.id, name: many ? d.name : "observed rate", color: seriesColor(i + 1), shape: seriesShape(i + 1),
    points: d.report.reliability.map((b) => ({ x: b.predicted, y: b.observed, low: b.low, high: b.high })),
  }));
  return (
    <Figure title="Calibration" note="Observed rate for each band of predicted probability, with 95% intervals. On the dashed line, predictions mean what they say."
      legend={many && <Legend items={series} />}
      table={{
        head: ["Predicted", ...(many ? ["Series"] : []), "Observed", "95% interval", "Rows"],
        rows: items.flatMap((d) => d.report.reliability.map((b) => [
          percent(b.predicted), ...(many ? [d.name] : []), percent(b.observed), `${percent(b.low)} to ${percent(b.high)}`, integer(b.n)])),
      }}>
      <LineChart square diagonal x={[0, 1]} y={[0, 1]} xLabel="Predicted probability" yLabel="Observed rate" xFormat={pc} yFormat={pc}
        summary={items.map((d) => `${d.name}: calibration error ${fixed(d.report.calibration_error)}`).join(". ")}
        at={(x) => `Predicted ${percent(x)}`} series={series} />
    </Figure>
  );
}

export function ScoreChart({ report, positive }: { report: ClassificationReport; positive: string }) {
  const h = report.score_histogram;
  return (
    <Figure title="Scores by true class" note={`Rows that are ${positive} are drawn above the axis, all others below. A good model pushes them to opposite ends.`}
      table={{
        head: ["Score", `Rows that are ${positive}`, "All other rows"],
        rows: h.positive.map((p, i) => [`${fixed(h.edges[i], 2)} to ${fixed(h.edges[i + 1], 2)}`, p, h.negative[i]]),
      }}>
      <Histogram edges={h.edges} above={h.positive} below={h.negative} names={[`rows that are ${positive}`, "other rows"]} height={220}
        xFormat={(v) => fixed(v, 2)} summary={`Score distributions of ${integer(report.n)} rows, split by true class.`} />
    </Figure>
  );
}

export function Confusion({ report, positive }: { report: ClassificationReport; positive: string }) {
  const { tp, tn, fp, fn } = report.confusion;
  const cell = (count: number, row: number, right: boolean) => (
    <td className={right ? "right" : "wrong"}><b>{integer(count)}</b><span>{percent(count / Math.max(row, 1))} of the row, {right ? "correct" : "wrong"}</span></td>
  );
  return (
    <div className="scroll">
      <table className="confusion">
        <caption>Predictions at a threshold of 0.5</caption>
        <thead><tr><td /><th scope="col">Predicted {positive}</th><th scope="col">Predicted other</th></tr></thead>
        <tbody>
          <tr><th scope="row">Truly {positive}</th>{cell(tp, tp + fn, true)}{cell(fn, tp + fn, false)}</tr>
          <tr><th scope="row">Truly other</th>{cell(fp, fp + tn, false)}{cell(tn, fp + tn, true)}</tr>
        </tbody>
      </table>
    </div>
  );
}

const day = (iso: string) => new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
const fullDay = (iso: string) => new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });

export function ForecastChart({ report, value }: { report: BacktestReport; value: string }) {
  const n = report.time.length;
  const ticks = Array.from({ length: Math.min(6, n) }, (_, i) => Math.round((i * (n - 1)) / Math.max(1, Math.min(6, n) - 1)));
  const points = (ys: number[]) => ys.map((y, x) => ({ x, y }));
  const items = [
    { name: "Actual", color: "var(--ink)" }, { name: "Predicted", color: seriesColor(1), dash: true },
  ];
  return (
    <Figure title={`${value}: actual and predicted`}
      note={report.failing_periods.length ? "Shaded periods have significantly higher error than the rest." : "No period has significantly higher error than the rest."}
      legend={<Legend items={items} />}
      table={{
        head: ["Date", "Actual", "Predicted", "Days ahead"],
        rows: report.time.map((t, i) => [fullDay(t), compact(report.actual[i], 4), compact(report.predicted[i], 4), report.horizon[i]]),
      }}>
      <LineChart height={320} x={[0, n - 1]} y={extent([...report.actual, ...report.predicted])}
        xLabel="" yLabel={value} xFormat={(v) => day(report.time[Math.round(v)] ?? report.time[0])} yFormat={(v) => compact(v)}
        xTicks={ticks.map((t) => ({ value: t, label: day(report.time[t]) }))} at={(x) => fullDay(report.time[x])}
        summary={`${n} backtested values with a mean absolute error of ${compact(report.mae)}.`}
        bands={report.failing_periods.map((p) => ({ from: p.start, to: p.stop - 1, label: "High error" }))}
        series={[
          { id: "actual", ...items[0], points: points(report.actual) },
          { id: "predicted", ...items[1], points: points(report.predicted) },
        ]} />
    </Figure>
  );
}
