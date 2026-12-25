import type { Metadata } from "next";
import { MonitorNew } from "@/features/monitoring";

export const metadata: Metadata = { title: "New monitor" };

export default async function Page({ params }: { params: Promise<{ pid: string }> }) {
  const { pid } = await params;
  return <MonitorNew pid={pid} />;
}
