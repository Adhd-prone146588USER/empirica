import type { Metadata } from "next";
import { MonitorView } from "@/features/monitoring";

export const metadata: Metadata = { title: "Monitor" };

export default async function Page({ params }: { params: Promise<{ pid: string; id: string }> }) {
  const { pid, id } = await params;
  return <MonitorView pid={pid} id={id} />;
}
