import type { Metadata } from "next";
import { InvestigationNew } from "@/features/investigations/pages";

export const metadata: Metadata = { title: "New investigation" };

export default async function Page({ params }: { params: Promise<{ pid: string }> }) {
  const { pid } = await params;
  return <InvestigationNew pid={pid} />;
}
