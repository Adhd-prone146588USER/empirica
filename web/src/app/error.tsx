"use client";
import { ErrorNote } from "@/components/ui";

export default function ErrorPage({ error, reset }: { error: Error & { digest?: string }; reset: () => void }) {
  return (
    <main id="main" className="page">
      <ErrorNote title="This page stopped working" retry={reset}
        error={new Error(`Your data is safe. Try again, and if it keeps happening, report this message: ${error.message || error.digest || "no details"}`)} />
    </main>
  );
}
