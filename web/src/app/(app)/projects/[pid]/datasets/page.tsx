import type { Metadata } from "next";
import { DatasetList } from "@/features/datasets";

export const metadata: Metadata = { title: "Datasets" };

export default async function Page({ params }: { params: Promise<{ pid: string }> }) {
  const { pid } = await params;
  return <DatasetList pid={pid} />;
}
