import type { Metadata } from "next";
import { ExperimentView } from "@/features/experiments";

export const metadata: Metadata = { title: "Experiment" };

export default async function Page({ params }: { params: Promise<{ pid: string; id: string }> }) {
  const { pid, id } = await params;
  return <ExperimentView pid={pid} id={id} />;
}
