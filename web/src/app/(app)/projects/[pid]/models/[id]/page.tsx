import type { Metadata } from "next";
import { ModelView } from "@/features/models";

export const metadata: Metadata = { title: "Model" };

export default async function Page({ params }: { params: Promise<{ pid: string; id: string }> }) {
  const { pid, id } = await params;
  return <ModelView pid={pid} id={id} />;
}
