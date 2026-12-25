"use client";
import Link from "next/link";
import { useParams, usePathname, useRouter } from "next/navigation";
import { useEffect, useRef, type ReactNode } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { api, ApiError } from "@/lib/api";
import { useMe, useProject } from "@/lib/queries";
import { Button, ErrorNote, Loading } from "./ui";

/** An interval with the observed value drawn through it: the comparison every screen is about. */
export function Emblem() {
  return (
    <svg className="emblem" width="26" height="22" viewBox="0 0 26 22" aria-hidden="true">
      <path d="M2 11h15" stroke="var(--series-1)" strokeWidth="5" strokeLinecap="round" opacity=".45" />
      <circle cx="9.5" cy="11" r="3.6" fill="var(--series-1)" />
      <path d="M21 1v20" stroke="var(--ink)" strokeWidth="2.4" />
    </svg>
  );
}

export function ThemeButton() {
  function flip() {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    const next = dark ? "light" : "dark";
    root.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch { /* Storage may be blocked; the choice lasts for this page. */ }
  }
  return (
    <Button kind="text" onClick={flip} aria-label="Switch between light and dark theme" title="Switch theme">
      <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.5" /><path d="M8 1.5a6.5 6.5 0 0 1 0 13Z" fill="currentColor" /></svg>
    </Button>
  );
}

const NAV = [
  ["", "Overview"], ["/datasets", "Datasets"], ["/models", "Models"], ["/investigations", "Investigations"],
  ["/experiments", "Experiments"], ["/monitoring", "Monitoring"], ["/settings", "Settings"],
] as const;

function ProjectNav({ pid }: { pid: string }) {
  const path = usePathname();
  const project = useProject(pid);
  const root = `/projects/${pid}`;
  const tabs = useRef<HTMLUListElement>(null);
  useEffect(() => {
    // On narrow screens the tabs scroll sideways; keep the open one in view.
    const list = tabs.current, tab = list?.querySelector<HTMLElement>("[aria-current]");
    if (list && tab) list.scrollLeft = tab.offsetLeft - list.offsetLeft - 24;
  }, [path]);
  return (
    <nav className="project-nav" aria-label="Project">
      <Link className="project-name" href={root}>{project.data?.name ?? "Project"}</Link>
      <ul ref={tabs}>
        {NAV.map(([suffix, label]) => {
          const href = root + suffix;
          const current = suffix ? path === href || path.startsWith(`${href}/`) : path === root;
          return <li key={label}><Link href={href} aria-current={current ? "page" : undefined}>{label}</Link></li>;
        })}
      </ul>
    </nav>
  );
}

/** Frame around every signed-in page. Children wait until the session is known to be good. */
export function Shell({ children }: { children: ReactNode }) {
  const me = useMe();
  const { pid } = useParams<{ pid?: string }>();
  const router = useRouter();
  const client = useQueryClient();
  async function signOut() {
    try { await api("/auth/logout", { method: "POST" }); } catch { /* Already signed out. */ }
    client.clear();
    router.replace("/sign-in");
  }
  const signedOut = me.error instanceof ApiError && me.error.status === 401;
  return (
    <>
      <header className="top">
        <div className="top-row">
          <Link href="/" className="wordmark"><Emblem />Empirica</Link>
          <nav aria-label="Account" className="top-links">
            <Link href="/">Projects</Link>
            {!pid && <Link href="/settings">Settings</Link>}
            {me.data && <span className="who">{me.data.email}</span>}
            <ThemeButton />
            <Button kind="text" onClick={signOut}>Sign out</Button>
          </nav>
        </div>
        {pid && <ProjectNav pid={pid} />}
      </header>
      <main id="main" className="page" tabIndex={-1}>
        {me.data ? children
          : me.error && !signedOut ? <ErrorNote error={me.error} retry={() => me.refetch()} />
            : <Loading what={signedOut ? "Going to sign in" : "Opening your notebook"} />}
      </main>
    </>
  );
}
