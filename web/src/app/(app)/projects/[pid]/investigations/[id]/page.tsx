import type { Metadata } from "next";
import { InvestigationView } from "@/features/investigations/pages";

export const metadata: Metadata = { title: "Investigation" };

export default async function Page({ params }: { params: Promise<{ pid: string; id: string }> }) {
  const { pid, id } = await params;
  return <InvestigationView pid={pid} id={id} />;
}
