import type { Metadata } from "next";
import { MonitorList } from "@/features/monitoring";

export const metadata: Metadata = { title: "Monitoring" };

export default async function Page({ params }: { params: Promise<{ pid: string }> }) {
  const { pid } = await params;
  return <MonitorList pid={pid} />;
}
