import type { Metadata } from "next";
import { ModelList } from "@/features/models";

export const metadata: Metadata = { title: "Models" };

export default async function Page({ params }: { params: Promise<{ pid: string }> }) {
  const { pid } = await params;
  return <ModelList pid={pid} />;
}
