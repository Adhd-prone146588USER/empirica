import type { Metadata } from "next";
import { RepairLab } from "@/features/repairs";

export const metadata: Metadata = { title: "Repairs" };

export default async function Page({ params }: { params: Promise<{ pid: string; id: string }> }) {
  const { pid, id } = await params;
  return <RepairLab pid={pid} id={id} />;
}
