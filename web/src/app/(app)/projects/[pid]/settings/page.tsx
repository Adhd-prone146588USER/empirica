import type { Metadata } from "next";
import { Settings } from "@/features/settings";

export const metadata: Metadata = { title: "Settings" };

export default async function Page({ params }: { params: Promise<{ pid: string }> }) {
  const { pid } = await params;
  return <Settings pid={pid} />;
}
