import type { Metadata } from "next";
import { InvestigationList } from "@/features/investigations/pages";

export const metadata: Metadata = { title: "Investigations" };

export default async function Page({ params }: { params: Promise<{ pid: string }> }) {
  const { pid } = await params;
  return <InvestigationList pid={pid} />;
}
