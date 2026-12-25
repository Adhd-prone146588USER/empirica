"use client";
import { useQueryClient } from "@tanstack/react-query";
import { useRouter, useSearchParams } from "next/navigation";
import { useState, type FormEvent } from "react";
import { Emblem, ThemeButton } from "@/components/shell";
import { Button, ErrorNote, Field, Notice } from "@/components/ui";
import { safeReturnPath } from "@/lib/api";
import type { User } from "@/lib/payloads";
import { useSend } from "@/lib/queries";

const SHORTEST = 12;

export function SignIn() {
  const params = useSearchParams();
  const router = useRouter();
  const client = useQueryClient();
  const [mode, setMode] = useState<"in" | "up">(params.get("mode") === "register" ? "up" : "in");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [short, setShort] = useState(false);
  const send = useSend<void, User>(
    () => ({ path: mode === "in" ? "/auth/login" : "/auth/register", json: { email, password } }),
    (user) => {
      client.clear();
      client.setQueryData(["me"], user);
      router.replace(safeReturnPath(params.get("next")));
    },
  );
  function submit(e: FormEvent) {
    e.preventDefault();
    const bad = mode === "up" && password.length < SHORTEST;
    setShort(bad);
    if (!bad) send.mutate();
  }
  const up = mode === "up";
  return (
    <main id="main" className="gate">
      <div className="gate-top"><span className="wordmark"><Emblem />Empirica</span><ThemeButton /></div>
      <div className="gate-sheet">
        <div className="gate-about">
          <p className="gate-claim">Find out why a model fails, by experiment.</p>
          <GateFigure />
          <p>A model that works overall can still fail one group of cases. Empirica finds the group, works out what each possible cause would look like in your data, and runs the experiments that tell the causes apart.</p>
          <p>When the evidence cannot settle it, Empirica says so and names what would.</p>
        </div>
        <form className="form" onSubmit={submit} noValidate>
          <h1>{up ? "Create an account" : "Sign in"}</h1>
          {params.get("expired") && !send.error && <Notice tone="waiting"><p>Your session has ended. Sign in to go back to where you were.</p></Notice>}
          <Field label="Email">{(ids) => <input {...ids} type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} />}</Field>
          <Field label="Password" hint={up ? `At least ${SHORTEST} characters.` : undefined}
            error={short ? `The password needs at least ${SHORTEST} characters.` : null}>
            {(ids) => <input {...ids} type="password" autoComplete={up ? "new-password" : "current-password"} required value={password} onChange={(e) => setPassword(e.target.value)} />}
          </Field>
          {send.error && <ErrorNote error={send.error} title={up ? "The account was not created" : "Sign-in failed"} />}
          <div className="row">
            <Button type="submit" kind="primary" busy={send.isPending || send.isSuccess} disabled={!email || !password}>{up ? "Create account" : "Sign in"}</Button>
            <Button kind="text" onClick={() => { setMode(up ? "in" : "up"); send.reset(); setShort(false); }}>{up ? "Sign in instead" : "Create an account"}</Button>
          </div>
        </form>
      </div>
    </main>
  );
}

/** How to read the central figure of the product, drawn with labels instead of numbers. */
function GateFigure() {
  const rows = [
    { label: "If the labels are wrong", x: 216, color: "var(--series-2)", says: "consistent" },
    { label: "If examples are too few", x: 96, color: "var(--series-3)", says: "misses" },
    { label: "If the relationship changed", x: 78, color: "var(--series-6)", says: "misses" },
  ];
  return (
    <svg className="gate-figure" viewBox="0 0 520 172" role="img"
      aria-label="Diagram: each explanation predicts a range of results for an experiment. The observed result falls inside one range and outside the others.">
      <text x="428" y="16" textAnchor="end" className="flag-text">What the experiment showed</text>
      {rows.map((r, i) => (
        <g key={r.label} transform={`translate(0 ${48 + i * 44})`}>
          <text x="0" y="5">{r.label}</text>
          <line x1={200 + r.x - 34} x2={200 + r.x + 34} y1="0" y2="0" stroke={r.color} strokeWidth="9" strokeLinecap="round" opacity=".4" />
          <circle cx={200 + r.x} cy="0" r="6" fill={r.color} />
          <text x="486" y="5" className="faint">{r.says === "misses" ? "miss" : "fits"}</text>
        </g>
      ))}
      <line x1="434" x2="434" y1="4" y2="160" stroke="var(--ink)" strokeWidth="3" />
    </svg>
  );
}
