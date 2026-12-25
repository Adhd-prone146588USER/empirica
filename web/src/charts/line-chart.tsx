"use client";
import { scaleLinear } from "d3-scale";
import { curveLinear, line } from "d3-shape";
import { useMemo, useState, type KeyboardEvent, type PointerEvent } from "react";
import { useWidth } from "./figure";
import { nearestIndex, spreadLabels } from "./geometry";
import { Key, Marker, type Shape } from "./marks";

export interface Point { x: number; y: number; low?: number; high?: number }
export interface Series {
  id: string; name: string; color: string; points: Point[]; shape?: Shape; dash?: boolean;
  /** Draw thinner, for series that are context rather than subject. */
  quiet?: boolean;
  /** Name shown at the right end; left out when undefined. */
  endLabel?: string;
}
export interface LineChartProps {
  /** Read out by screen readers in place of the drawing. */
  summary: string;
  series: Series[];
  x: [number, number];
  y: [number, number];
  xLabel: string;
  yLabel: string;
  xFormat: (v: number) => string;
  yFormat: (v: number) => string;
  xTicks?: { value: number; label: string }[];
  /** Replace crowded tick labels by their position. */
  numbered?: boolean;
  /** Shown at the top of the readout. */
  at?: (x: number) => string;
  references?: { y: number; label: string }[];
  diagonal?: boolean;
  bands?: { from: number; to: number; label: string }[];
  height?: number;
  square?: boolean;
}

export function LineChart(p: LineChartProps) {
  const [ref, full] = useWidth();
  const width = p.square ? Math.min(full, 420) : full;
  const height = p.square ? width : (p.height ?? 280);
  const labelled = p.series.filter((s) => s.endLabel && s.points.length);
  const longest = Math.max(0, ...labelled.map((s) => s.endLabel!.length));
  const right = labelled.length && width > 520 ? Math.min(210, 22 + longest * 7.2) : 14;
  const box = { left: 46, right: width - right, top: 24, bottom: height - 42 };
  const sx = scaleLinear().domain(p.x).range([box.left, box.right]);
  const sy = scaleLinear().domain(p.y).range([box.bottom, box.top]);
  const path = line<Point>().x((d) => sx(d.x)).y((d) => sy(d.y)).curve(curveLinear);
  const xs = useMemo(
    () => [...new Set(p.series.flatMap((s) => s.points.map((q) => q.x)))].sort((a, b) => a - b),
    [p.series],
  );
  const [index, setIndex] = useState<number | null>(null);
  const active = index !== null && xs[index] !== undefined ? xs[index] : null;

  function move(e: PointerEvent<SVGSVGElement>) {
    const left = e.currentTarget.getBoundingClientRect().left;
    setIndex(nearestIndex(xs, sx.invert(e.clientX - left)));
  }
  function key(e: KeyboardEvent) {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (step) {
      e.preventDefault();
      setIndex((i) => Math.min(xs.length - 1, Math.max(0, i === null ? 0 : i + step)));
    } else if (e.key === "Escape") setIndex(null);
  }

  const readout = active === null ? [] : p.series.flatMap((s) => {
    const q = s.points[nearestIndex(s.points.map((d) => d.x), active)];
    return q ? [{ s, q }] : [];
  });
  const xTicks = p.xTicks ?? sx.ticks(Math.max(3, Math.min(8, Math.floor(width / 90)))).map((value) => ({ value, label: p.xFormat(value) }));
  const slot = (box.right - box.left) / Math.max(1, xTicks.length - 1);
  // When any label is too long for its slot, number them all: the log uses the same numbers.
  const crowded = !!p.numbered && xTicks.some((t) => t.label.length > Math.max(4, Math.floor(slot / 6.4)));
  const ends = spreadLabels(labelled.map((s) => sy(s.points[s.points.length - 1].y)), 15, box.top, box.bottom);

  // Keep a reference label on the side of its line that the data leaves free.
  const ys = p.series.flatMap((s) => s.points.map((q) => q.y));
  const below = (y: number) => ys.reduce((a, b) => a + b, 0) / Math.max(1, ys.length) >= y;

  return (
    <div className="chart" ref={ref}>
      <svg width={width} height={height} role="img" aria-label={p.summary} tabIndex={0}
        onPointerMove={move} onPointerDown={move} onPointerLeave={() => setIndex(null)} onKeyDown={key} onBlur={() => setIndex(null)}>
        {p.bands?.map((b) => (
          <g key={`${b.from}-${b.to}`}>
            <rect className="band" x={sx(b.from)} width={Math.max(2, sx(b.to) - sx(b.from))} y={box.top} height={box.bottom - box.top} />
            <text className="band-label" x={Math.min(sx(b.from) + 4, box.right - 60)} y={box.top + 12}>{b.label}</text>
          </g>
        ))}
        {sy.ticks(height < 200 ? 3 : 5).map((t) => (
          <g key={t}>
            <line className="grid" x1={box.left} x2={box.right} y1={sy(t)} y2={sy(t)} />
            <text className="tick" x={box.left - 8} y={sy(t)} dy="0.32em" textAnchor="end">{p.yFormat(t)}</text>
          </g>
        ))}
        <line className="axis" x1={box.left} x2={box.right} y1={box.bottom} y2={box.bottom} />
        {xTicks.map((t, i) => {
          const edge = i === 0 ? "start" : i === xTicks.length - 1 && right < 40 ? "end" : "middle";
          const text = crowded && i > 0 ? `${i}` : t.label;
          return (
            <g key={t.value}>
              <line className="axis" x1={sx(t.value)} x2={sx(t.value)} y1={box.bottom} y2={box.bottom + 4} />
              <text className="tick" x={edge === "start" && p.xTicks ? sx(t.value) - 6 : sx(t.value)} y={box.bottom + 16} textAnchor={p.xTicks ? edge : "middle"}>{text}</text>
            </g>
          );
        })}
        <text className="axis-label" x={box.right} y={height - 6} textAnchor="end">{p.xLabel}</text>
        {p.diagonal && <line className="reference" x1={sx(p.x[0])} y1={sy(p.x[0])} x2={sx(p.x[1])} y2={sy(p.x[1])} />}
        {p.references?.map((r) => (
          <g key={r.label}>
            <line className="reference" x1={box.left} x2={box.right} y1={sy(r.y)} y2={sy(r.y)} />
            <text className="reference-label" x={box.left + 4} y={sy(r.y) + (below(r.y) ? 15 : -6)}>{r.label}</text>
          </g>
        ))}
        {p.series.map((s) => (
          <g key={s.id}>
            {s.points.map((q) => q.low !== undefined && q.high !== undefined && (
              <line key={`i${q.x}`} x1={sx(q.x)} x2={sx(q.x)} y1={sy(q.low)} y2={sy(q.high)} stroke={s.color} strokeWidth={1.5} opacity={0.65} />
            ))}
            <path d={path(s.points) ?? ""} fill="none" stroke={s.color} strokeWidth={s.quiet ? 1.25 : 2}
              strokeLinejoin="round" strokeLinecap="round" strokeDasharray={s.dash ? "6 4" : undefined} opacity={s.quiet ? 0.7 : 1} />
            {s.shape && s.points.map((q) => <Marker key={q.x} shape={s.shape!} x={sx(q.x)} y={sy(q.y)} color={s.color} size={s.quiet ? 3.5 : 5} />)}
          </g>
        ))}
        {right > 40 && labelled.map((s, i) => {
          const y = sy(s.points[s.points.length - 1].y);
          return (
            <g key={s.id}>
              <path className="leader" d={`M${box.right + 7},${y}L${box.right + 15},${ends[i]}`} />
              <text className="end-label" x={box.right + 18} y={ends[i]} dy="0.32em">{s.endLabel}</text>
            </g>
          );
        })}
        {active !== null && <line className="crosshair" x1={sx(active)} x2={sx(active)} y1={box.top} y2={box.bottom} />}
        <text className="axis-label" x={0} y={10}>{p.yLabel}</text>
      </svg>
      <div className="readout" aria-live="polite" hidden={active === null}
        style={active === null ? undefined : { left: `${(100 * Math.min(Math.max(sx(active), 90), width - 90)) / full}%` }}>
        {active !== null && <>
          <p>{p.at ? p.at(active) : `${p.xLabel} ${p.xFormat(active)}`}</p>
          <ul>{readout.map(({ s, q }) => (
            <li key={s.id}><Key color={s.color} shape={s.shape} dash={s.dash} /><b>{p.yFormat(q.y)}</b> {s.name}
              {q.low !== undefined && q.high !== undefined && <span> ({p.yFormat(q.low)} to {p.yFormat(q.high)})</span>}
            </li>
          ))}</ul>
        </>}
      </div>
    </div>
  );
}

export function Legend({ items }: { items: { name: string; color: string; shape?: Shape; dash?: boolean }[] }) {
  return (
    <ul className="legend">
      {items.map((i) => <li key={i.name}><Key color={i.color} shape={i.shape} dash={i.dash} />{i.name}</li>)}
    </ul>
  );
}
