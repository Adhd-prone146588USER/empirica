import type { Metadata } from "next";
import { DatasetView } from "@/features/datasets";

export const metadata: Metadata = { title: "Dataset" };

export default async function Page({ params }: { params: Promise<{ pid: string; id: string }> }) {
  const { pid, id } = await params;
  return <DatasetView pid={pid} id={id} />;
}
