import type { JSX } from "react";
import { CAUSE_ORDER } from "@/lib/dictionary";

export type Shape = "circle" | "square" | "triangle" | "diamond" | "down" | "bar" | "plus" | "ring";
const SHAPES: Shape[] = ["circle", "square", "triangle", "diamond", "down", "bar", "plus", "ring"];

export const seriesColor = (slot: number) => (slot >= 1 && slot <= 7 ? `var(--series-${slot})` : "var(--series-none)");
export const seriesShape = (slot: number): Shape => SHAPES[(slot - 1) % SHAPES.length];

/** Colour and marker belong to the cause and never change between charts. */
export function causeSlot(cause: string): number {
  const index = CAUSE_ORDER.indexOf(cause);
  return index === -1 ? 0 : index + 1;
}
export const causeColor = (cause: string) => seriesColor(causeSlot(cause));
export const causeShape = (cause: string): Shape => (causeSlot(cause) ? seriesShape(causeSlot(cause)) : "ring");

export function Marker({ shape, x, y, color, size = 5 }: {
  shape: Shape; x: number; y: number; color: string; size?: number;
}): JSX.Element {
  const common = { fill: color, stroke: "var(--sheet)", strokeWidth: 1.5 };
  const s = size;
  switch (shape) {
    case "circle": return <circle cx={x} cy={y} r={s} {...common} />;
    case "ring": return <circle cx={x} cy={y} r={s - 1} fill="var(--sheet)" stroke={color} strokeWidth={2} />;
    case "square": return <rect x={x - s + 0.5} y={y - s + 0.5} width={2 * s - 1} height={2 * s - 1} {...common} />;
    case "triangle": return <path d={`M${x},${y - s - 1}L${x + s + 1},${y + s}L${x - s - 1},${y + s}Z`} {...common} />;
    case "down": return <path d={`M${x},${y + s + 1}L${x + s + 1},${y - s}L${x - s - 1},${y - s}Z`} {...common} />;
    case "diamond": return <path d={`M${x},${y - s - 1}L${x + s + 1},${y}L${x},${y + s + 1}L${x - s - 1},${y}Z`} {...common} />;
    case "bar": return <rect x={x - s - 0.5} y={y - 3} width={2 * s + 1} height={6} {...common} />;
    case "plus": return <path d={`M${x - 2},${y - s}h4v${s - 2}h${s - 2}v4h${-(s - 2)}v${s - 2}h-4v${-(s - 2)}h${-(s - 2)}v-4h${s - 2}Z`} {...common} />;
  }
}

export function Key({ shape, color, dash }: { shape?: Shape; color: string; dash?: boolean }) {
  return (
    <svg className="key" width={shape ? 24 : 18} height={14} aria-hidden="true">
      <line x1={0} x2={shape ? 24 : 18} y1={7} y2={7} stroke={color} strokeWidth={2} strokeDasharray={dash ? "5 3" : undefined} />
      {shape && <Marker shape={shape} x={12} y={7} color={color} size={4.5} />}
    </svg>
  );
}
