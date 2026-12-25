import type { Metadata } from "next";
import { ModelCompare } from "@/features/models";

export const metadata: Metadata = { title: "Compare models" };

export default async function Page({ params }: { params: Promise<{ pid: string }> }) {
  const { pid } = await params;
  return <ModelCompare pid={pid} />;
}
