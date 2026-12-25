import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = { title: "Page not found" };

export default function NotFound() {
  return (
    <main id="main" className="page lone">
      <h1>There is no page at this address</h1>
      <p>The link may be old, or the item may have been deleted.</p>
      <p><Link href="/">Go to your projects</Link></p>
    </main>
  );
}
