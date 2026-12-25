import type { Metadata } from "next";
import { ModelForm } from "@/features/models";

export const metadata: Metadata = { title: "Register model" };

export default async function Page({ params }: { params: Promise<{ pid: string }> }) {
  const { pid } = await params;
  return <ModelForm pid={pid} />;
}
