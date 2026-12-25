"use client";
import Link from "next/link";
import { edgePath, layoutGraph, type GraphEdge, type GraphNode } from "./geometry";

const SIZE = { width: 144, height: 74, gapX: 28, gapY: 12 };
const PAD = 6;
const LINE = 19;
const clip = (text: string, n: number) => (text.length > n ? `${text.slice(0, n - 1)}\u2026` : text);

/** At most two lines, broken between words. */
export function twoLines(text: string): string[] {
  if (text.length <= LINE) return [text];
  const space = text.lastIndexOf(" ", LINE);
  const at = space > 5 ? space : LINE;
  return [text.slice(0, at), clip(text.slice(at).trim(), LINE)];
}

/** Where a result came from and what came of it. Every box with an address is a link. */
export function Lineage({ nodes, edges }: { nodes: GraphNode[]; edges: GraphEdge[] }) {
  const graph = layoutGraph(nodes, SIZE);
  const place = new Map(graph.nodes.map((n) => [n.id, n]));
  const width = graph.width + 2 * PAD, height = graph.height + 2 * PAD;
  const middle = SIZE.height / 2;
  return (
     
    <div className="scroll lineage" role="region" aria-label="Lineage graph" tabIndex={0}>
      <svg width={width} height={height} viewBox={`${-PAD} ${-PAD} ${width} ${height}`} role="group"
        aria-label={`Lineage of ${nodes.length} records, from datasets on the left to model versions on the right`}>
        {edges.map((e) => {
          const a = place.get(e.from), b = place.get(e.to);
          return a && b ? (
            <path key={`${e.from}-${e.to}`} className="edge"
              d={edgePath({ x: a.x + SIZE.width, y: a.y + middle }, { x: b.x, y: b.y + middle })} />
          ) : null;
        })}
        {graph.nodes.map((n) => {
          const box = (
            <>
              <rect width={SIZE.width} height={SIZE.height} rx={2} />
              <text x={10} y={17} className="node-kind">{n.kind}</text>
              {twoLines(n.label).map((l, i) => <text key={i} x={10} y={33 + 15 * i} className="node-label">{l}</text>)}
              <text x={10} y={65} className="node-detail">{clip(n.detail, 23)}</text>
              <title>{`${n.kind}: ${n.label}. ${n.detail}`}</title>
            </>
          );
          return (
            <g key={n.id} transform={`translate(${n.x},${n.y})`} className={n.current ? "node current" : "node"}>
              {n.href && !n.current
                ? <Link href={n.href} aria-label={`${n.kind}: ${n.label}. ${n.detail}`}>{box}</Link>
                : <g aria-current={n.current ? "page" : undefined}>{box}</g>}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
