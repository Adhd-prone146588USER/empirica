import type { Metadata } from "next";
import { Overview } from "@/features/overview";

export const metadata: Metadata = { title: "Overview" };

export default async function Page({ params }: { params: Promise<{ pid: string }> }) {
  const { pid } = await params;
  return <Overview pid={pid} />;
}
