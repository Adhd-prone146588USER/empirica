"use client";
import { useEffect, useRef, useState, type ReactNode } from "react";

export interface TableData { head: string[]; rows: (string | number)[][] }

/** A chart with its caption and the same numbers as a table. */
export function Figure({ title, note, legend, table, children, hideTitle }: {
  title: string; note?: ReactNode; legend?: ReactNode; table?: TableData; children: ReactNode; hideTitle?: boolean;
}) {
  const [open, setOpen] = useState(false);
  return (
    <figure className="figure">
      <figcaption className={hideTitle ? "sr" : undefined}>
        <strong>{title}</strong>{note && <span>{note}</span>}
      </figcaption>
      {legend}
      {children}
      {table && (
        <details className="figure-data" onToggle={(e) => setOpen(e.currentTarget.open)}>
          <summary>Show the numbers<span className="sr"> behind {title}</span></summary>
          {open && (
            <div className="scroll">
              <table>
                <thead><tr>{table.head.map((h) => <th key={h} scope="col">{h}</th>)}</tr></thead>
                <tbody>{table.rows.map((r, i) => (
                  <tr key={i}>{r.map((c, j) => (j === 0 ? <th key={j} scope="row">{c}</th> : <td key={j}>{c}</td>))}</tr>
                ))}</tbody>
              </table>
            </div>
          )}
        </details>
      )}
    </figure>
  );
}

export function useWidth(initial = 640) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(initial);
  useEffect(() => {
    const node = ref.current;
    if (!node || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) => {
      const next = Math.round(entry.contentRect.width);
      if (next > 0) setWidth(next);
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}
