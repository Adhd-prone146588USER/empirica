import type { Metadata } from "next";
import { DatasetUpload } from "@/features/datasets";

export const metadata: Metadata = { title: "Upload dataset" };

export default async function Page({ params }: { params: Promise<{ pid: string }> }) {
  const { pid } = await params;
  return <DatasetUpload pid={pid} />;
}
