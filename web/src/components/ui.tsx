"use client";
import Link from "next/link";
import { useEffect, useId, useRef, useState, type ButtonHTMLAttributes, type JSX, type ReactNode } from "react";
import { ApiError } from "@/lib/api";
import { STATUS, words, type Tone } from "@/lib/dictionary";
import { dateTime, shortHash } from "@/lib/format";

/* ---------- Page structure: headings sit in the margin, content beside the rule ---------- */

export interface Crumb { href: string; label: string }

export function PageHead({ title, crumbs, status, children, actions }: {
  title: string; crumbs?: Crumb[]; status?: ReactNode; children?: ReactNode; actions?: ReactNode;
}) {
  return (
    <header className="page-head">
      {crumbs && crumbs.length > 0 && (
        <nav aria-label="Breadcrumb" className="crumbs">
          <ol>{crumbs.map((c) => <li key={c.href}><Link href={c.href}>{c.label}</Link></li>)}</ol>
        </nav>
      )}
      <div className="page-title">
        <h1>{title}</h1>
        {status}
        {actions && <div className="actions">{actions}</div>}
      </div>
      {children && <div className="lede">{children}</div>}
    </header>
  );
}

export function Section({ title, note, children, id, actions }: {
  title: string; note?: ReactNode; children: ReactNode; id?: string; actions?: ReactNode;
}) {
  const heading = useId();
  return (
    <section className="section" aria-labelledby={heading} id={id}>
      <div className="margin">
        <h2 id={heading}>{title}</h2>
        {note && <div className="margin-note">{note}</div>}
        {actions && <div className="margin-actions">{actions}</div>}
      </div>
      <div className="body">{children}</div>
    </section>
  );
}

/* ---------- Status: always a shape and a word ---------- */

const SHAPES: Record<Tone, JSX.Element> = {
  good: <circle cx="6" cy="6" r="4.5" fill="currentColor" />,
  active: <><circle cx="6" cy="6" r="4.5" fill="none" stroke="currentColor" strokeWidth="1.5" opacity=".35" /><path d="M6 1.5A4.5 4.5 0 0 1 10.5 6" fill="none" stroke="currentColor" strokeWidth="2" /></>,
  waiting: <path d="M6 1 11 6 6 11 1 6Z" fill="none" stroke="currentColor" strokeWidth="1.8" />,
  bad: <path d="M2 2 10 10M10 2 2 10" stroke="currentColor" strokeWidth="2.2" />,
  quiet: <path d="M1.5 6h9" stroke="currentColor" strokeWidth="2.2" />,
};

export function Mark({ tone, children }: { tone: Tone; children: ReactNode }) {
  return (
    <span className={`mark ${tone}`}>
      <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">{SHAPES[tone]}</svg>
      <span>{children}</span>
    </span>
  );
}

export function StatusMark({ status }: { status: string }) {
  const known = STATUS[status] ?? { label: words(status), tone: "quiet" as Tone };
  return <Mark tone={known.tone}>{known.label}</Mark>;
}

/* ---------- Controls ---------- */

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  kind?: "primary" | "plain" | "danger" | "text"; busy?: boolean;
};
export function Button({ kind = "plain", busy = false, disabled, children, type = "button", ...rest }: ButtonProps) {
  return (
    <button type={type} className={`button ${kind}`} disabled={disabled || busy} aria-busy={busy || undefined} {...rest}>
      {children}
    </button>
  );
}

export function LinkButton({ href, kind = "plain", children }: {
  href: string; kind?: "primary" | "plain"; children: ReactNode;
}) {
  return <Link href={href} className={`button ${kind}`}>{children}</Link>;
}

export function Field({ label, hint, error, children }: {
  label: string; hint?: ReactNode; error?: string | null;
  children: (ids: { id: string; "aria-describedby"?: string; "aria-invalid"?: boolean }) => ReactNode;
}) {
  const id = useId();
  const described = [hint ? `${id}-hint` : "", error ? `${id}-error` : ""].filter(Boolean).join(" ");
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      {children({ id, "aria-describedby": described || undefined, "aria-invalid": error ? true : undefined })}
      {hint && <p className="hint" id={`${id}-hint`}>{hint}</p>}
      {error && <p className="field-error" id={`${id}-error`}>{error}</p>}
    </div>
  );
}

/* ---------- States ---------- */

export function Loading({ what = "Loading" }: { what?: string }) {
  return (
    <div className="loading" role="status">
      <span>{what}</span>
      <i /><i /><i />
    </div>
  );
}

export function ErrorNote({ error, retry, title }: { error: Error; retry?: () => void; title?: string }) {
  const api = error instanceof ApiError ? error : null;
  return (
    <div className="notice bad" role="alert">
      <p className="notice-title">{title ?? (api?.status === 404 ? "Not found" : "This did not work")}</p>
      <p>{error.message}</p>
      {api?.requestId && <p className="fine">Request <code>{api.requestId}</code></p>}
      {retry && <Button onClick={retry}>Try again</Button>}
    </div>
  );
}

export function Notice({ tone = "quiet", title, children }: { tone?: Tone; title?: string; children: ReactNode }) {
  return (
    <div className={`notice ${tone}`}>
      {title && <p className="notice-title">{title}</p>}
      {children}
    </div>
  );
}

export function Empty({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="empty">
      <p className="empty-title">{title}</p>
      {children}
      {action && <div className="row">{action}</div>}
    </div>
  );
}

interface QueryLike<T> { data: T | undefined; error: Error | null; refetch: () => unknown }

/** Loading, error and data for one query. A failed refresh keeps the data on screen. */
export function Load<T>({ query, what, children }: {
  query: QueryLike<T>; what?: string; children: (data: T) => ReactNode;
}) {
  if (query.data === undefined) {
    return query.error
      ? <ErrorNote error={query.error} retry={() => query.refetch()} />
      : <Loading what={what} />;
  }
  return (
    <>
      {query.error && <ErrorNote title="Could not refresh. Showing the last data received." error={query.error} retry={() => query.refetch()} />}
      {children(query.data)}
    </>
  );
}

export function Progress({ done, total, label }: { done: number; total: number; label: string }) {
  const known = total > 0;
  const share = known ? Math.min(done / total, 1) : 0;
  return (
    <div className="progress" role="progressbar" aria-label={label} aria-valuemin={0}
      aria-valuemax={known ? total : undefined} aria-valuenow={known ? done : undefined}>
      <div className={known ? "progress-fill" : "progress-fill unknown"} style={known ? { width: `${100 * share}%` } : undefined} />
    </div>
  );
}

/* ---------- Small readouts ---------- */

export function Facts({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="facts">
      {items.map(([term, value]) => <div key={term}><dt>{term}</dt><dd>{value}</dd></div>)}
    </dl>
  );
}

export function Hash({ value, label }: { value: string; label: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <span className="hash">
      <code title={value}>{shortHash(value)}</code>
      <button type="button" className="copy" aria-label={`Copy ${label}`} onClick={async () => {
        try {
          await navigator.clipboard.writeText(value);
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        } catch { setCopied(false); }
      }}>{copied ? "Copied" : "Copy"}</button>
    </span>
  );
}

export const Time = ({ iso }: { iso: string }) => <time dateTime={iso}>{dateTime(iso)}</time>;

export function Scroll({ label, children }: { label: string; children: ReactNode }) {
  // A scrolling region must be reachable by keyboard.
   
  return <div className="scroll" role="region" aria-label={label} tabIndex={0}>{children}</div>;
}

export function Confirm({ open, title, children, confirm, onConfirm, onClose, busy, error }: {
  open: boolean; title: string; children: ReactNode; confirm: string; busy?: boolean;
  onConfirm: () => void; onClose: () => void; error?: Error | null;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const heading = useId();
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    if (!open && dialog.open) dialog.close();
  }, [open]);
  return (
    <dialog ref={ref} aria-labelledby={heading} onClose={onClose}>
      <h2 id={heading}>{title}</h2>
      {children}
      {error && <ErrorNote error={error} />}
      <div className="row">
        <Button kind="danger" onClick={onConfirm} busy={busy}>{confirm}</Button>
        <Button onClick={onClose}>Keep</Button>
      </div>
    </dialog>
  );
}
