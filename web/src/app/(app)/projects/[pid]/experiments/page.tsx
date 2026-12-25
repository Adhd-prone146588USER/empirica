import type { Metadata } from "next";
import { ExperimentExplorer } from "@/features/experiments";

export const metadata: Metadata = { title: "Experiments" };

export default async function Page({ params }: { params: Promise<{ pid: string }> }) {
  const { pid } = await params;
  return <ExperimentExplorer pid={pid} />;
}
