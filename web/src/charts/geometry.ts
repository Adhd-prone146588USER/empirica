/** Chart geometry as pure functions, so it can be tested without drawing. */
import { bisector } from "d3-array";

/** Position of a value inside a domain, in percent, clamped to the plot. */
export function position(value: number, [low, high]: [number, number]): number {
  if (high === low) return 50;
  return Math.min(100, Math.max(0, (100 * (value - low)) / (high - low)));
}

/** Smallest domain covering the values and any values that must stay visible, with padding. */
export function extent(values: number[], include: number[] = [], pad = 0.05): [number, number] {
  const all = [...values, ...include].filter(Number.isFinite);
  if (!all.length) return [0, 1];
  const low = Math.min(...all), high = Math.max(...all);
  if (low === high) return [low - 0.5, high + 0.5];
  const room = (high - low) * pad;
  // An included bound (often zero) is a hard edge, not something to pad past.
  return [include.includes(low) ? low : low - room, include.includes(high) ? high : high + room];
}

export function nearestIndex(sorted: number[], value: number): number {
  if (!sorted.length) return -1;
  return bisector((d: number) => d).center(sorted, value);
}

/** Push labels apart vertically so none is closer than `gap`, staying within the bounds. */
export function spreadLabels(wanted: number[], gap: number, low: number, high: number): number[] {
  const order = wanted.map((y, i) => ({ y, i })).sort((a, b) => a.y - b.y);
  let floor = low;
  for (const item of order) {
    item.y = Math.max(item.y, floor);
    floor = item.y + gap;
  }
  let ceiling = high;
  for (const item of [...order].reverse()) {
    item.y = Math.min(item.y, ceiling);
    ceiling = item.y - gap;
  }
  const out = new Array<number>(wanted.length);
  for (const item of order) out[item.i] = item.y;
  return out;
}

export interface GraphNode { id: string; column: number; kind: string; label: string; detail: string; href?: string; current?: boolean }
export interface GraphEdge { from: string; to: string }
export interface PlacedNode extends GraphNode { x: number; y: number }

/** Columns left to right; nodes in a column are centred against the tallest one. */
export function layoutGraph(nodes: GraphNode[], size: { width: number; height: number; gapX: number; gapY: number }) {
  const columns = [...new Set(nodes.map((n) => n.column))].sort((a, b) => a - b);
  const groups = columns.map((c) => nodes.filter((n) => n.column === c));
  const tallest = Math.max(1, ...groups.map((g) => g.length));
  const step = size.height + size.gapY;
  const height = tallest * step - size.gapY;
  const placed: PlacedNode[] = groups.flatMap((group, c) => {
    const top = (height - (group.length * step - size.gapY)) / 2;
    return group.map((n, r) => ({ ...n, x: c * (size.width + size.gapX), y: top + r * step }));
  });
  return {
    nodes: placed, height,
    width: columns.length * (size.width + size.gapX) - size.gapX,
  };
}

/** A curve that leaves and enters horizontally. */
export function edgePath(from: { x: number; y: number }, to: { x: number; y: number }): string {
  const middle = (from.x + to.x) / 2;
  return `M${from.x},${from.y}C${middle},${from.y} ${middle},${to.y} ${to.x},${to.y}`;
}
