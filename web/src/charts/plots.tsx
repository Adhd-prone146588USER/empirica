"use client";
import { scaleLinear } from "d3-scale";
import { Fragment, useState, type ReactNode } from "react";
import { compact, integer } from "@/lib/format";
import { useWidth } from "./figure";
import { position } from "./geometry";

/**
 * Plots that are tables: each row holds a label, a drawing and its value, so the drawing needs no
 * separate text alternative. Positions are percentages and need no measuring.
 */

export interface IntervalRow {
  key: string; label: ReactNode; value: number; low?: number; high?: number; n?: number;
  text: string; flag?: ReactNode; emphasis?: boolean;
}

export function IntervalPlot({ rows, domain, format, references = [], labelHead, valueHead, axisLabel, caption, extra }: {
  rows: IntervalRow[]; domain: [number, number]; format: (v: number) => string;
  references?: { value: number; label: string }[]; labelHead: string; valueHead: string;
  axisLabel?: string; caption: string; extra?: { head: string; cell: (row: IntervalRow) => ReactNode };
}) {
  const ticks = scaleLinear().domain(domain).ticks(4).filter((t) => t >= domain[0] && t <= domain[1]);
  return (
    <div className="scroll">
      <table className="plot-table">
        <caption className="sr">{caption}</caption>
        <thead>
          <tr>
            <th scope="col">{labelHead}</th>
            <th className="plot-head" scope="col">
              <span className="sr">{axisLabel ?? valueHead}</span>
              <span className="plot-references" aria-hidden="true">
                {references.map((r) => <span key={r.label} style={{ left: `${position(r.value, domain)}%` }} className={position(r.value, domain) > 66 ? "to-left" : ""}>{r.label}</span>)}
              </span>
            </th>
            <th scope="col" className="num">{valueHead}</th>
            {extra && <th scope="col">{extra.head}</th>}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key} className={r.emphasis ? "emphasis" : undefined}>
              <th scope="row">{r.label}</th>
              <td className="plot">
                <svg aria-hidden="true">
                  {ticks.map((t) => <line key={t} className="grid" x1={`${position(t, domain)}%`} x2={`${position(t, domain)}%`} y1="0" y2="100%" />)}
                  {references.map((t) => <line key={t.label} className="reference" x1={`${position(t.value, domain)}%`} x2={`${position(t.value, domain)}%`} y1="0" y2="100%" />)}
                  {r.low !== undefined && r.high !== undefined && <line className="interval" x1={`${position(r.low, domain)}%`} x2={`${position(r.high, domain)}%`} y1="50%" y2="50%" />}
                  <circle className="dot" cx={`${position(r.value, domain)}%`} cy="50%" r="4.5" />
                </svg>
              </td>
              <td className="num">{r.text}{r.flag}</td>
              {extra && <td>{extra.cell(r)}</td>}
            </tr>
          ))}
        </tbody>
        <tfoot aria-hidden="true">
          <tr>
            <td>{axisLabel}</td>
            <td className="plot-axis">{ticks.map((t) => <span key={t} style={{ left: `${position(t, domain)}%` }}>{format(t)}</span>)}</td>
            <td />{extra && <td />}
          </tr>
        </tfoot>
      </table>
    </div>
  );
}

export interface BarRow { key: string; label: ReactNode; value: number; text: string; title?: string }

export function BarPlot({ rows, labelHead, valueHead, caption, max }: {
  rows: BarRow[]; labelHead: string; valueHead: string; caption: string; max?: number;
}) {
  const domain: [number, number] = [0, max ?? Math.max(1e-9, ...rows.map((r) => r.value))];
  return (
    <div className="scroll">
      <table className="plot-table bars">
        <caption className="sr">{caption}</caption>
        <thead><tr><th scope="col">{labelHead}</th><th className="plot-head"><span className="sr">Bar</span></th><th scope="col" className="num">{valueHead}</th></tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key} title={r.title}>
              <th scope="row">{r.label}</th>
              <td className="plot"><i className="bar" style={{ width: `${position(Math.max(r.value, 0), domain)}%` }} /></td>
              <td className="num">{r.text}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Histogram; with `below`, a second distribution is mirrored under the axis. */
export function Histogram({ edges, above, below, names, height = 150, xFormat = (v) => compact(v), summary, small }: {
  edges: number[]; above: number[]; below?: number[]; names: [string, string?]; height?: number;
  xFormat?: (v: number) => string; summary: string; small?: boolean;
}) {
  const [ref, width] = useWidth(small ? 220 : 560);
  const [hover, setHover] = useState<number | null>(null);
  const bottom = small ? 16 : 22;
  const top = Math.max(1, ...above, ...(below ?? []));
  const plot = height - bottom;
  const zero = below ? plot / 2 : plot;
  const scale = (below ? plot / 2 : plot) - 4;
  const x = scaleLinear().domain([edges[0], edges[edges.length - 1]]).range([0, width]);
  const ticks = small ? [edges[0], edges[edges.length - 1]] : x.ticks(6);
  return (
    <div className="chart" ref={ref}>
      <svg width={width} height={height} role="img" aria-label={summary} onPointerLeave={() => setHover(null)}>
        {above.map((count, i) => {
          const left = x(edges[i]), wide = Math.max(1, x(edges[i + 1]) - left - (small ? 1 : 2));
          const up = (count / top) * scale, down = ((below?.[i] ?? 0) / top) * scale;
          return (
            <Fragment key={i}>
              <rect className={`hist ${hover === i ? "lit" : ""}`} x={left} width={wide} y={zero - up} height={up} />
              {below && <rect className={`hist second ${hover === i ? "lit" : ""}`} x={left} width={wide} y={zero + 1} height={down} />}
              <rect fill="transparent" x={left} width={wide + 2} y={0} height={plot} onPointerEnter={() => setHover(i)} />
            </Fragment>
          );
        })}
        <line className="axis" x1={0} x2={width} y1={zero} y2={zero} />
        {ticks.map((t, i) => (
          <text key={t} className="tick" x={x(t)} y={height - 4} textAnchor={i === 0 ? "start" : i === ticks.length - 1 ? "end" : "middle"}>{xFormat(t)}</text>
        ))}
      </svg>
      <div className="readout" hidden={hover === null} style={hover === null ? undefined : { left: `${Math.min(Math.max((100 * x(edges[hover])) / width, 18), 82)}%` }}>
        {hover !== null && <>
          <p>{xFormat(edges[hover])} to {xFormat(edges[hover + 1])}</p>
          <ul>
            <li><b>{integer(above[hover])}</b> {names[0]}</li>
            {below && <li><b>{integer(below[hover])}</b> {names[1]}</li>}
          </ul>
        </>}
      </div>
    </div>
  );
}
