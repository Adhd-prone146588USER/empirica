import type { Metadata } from "next";
import { Workspace } from "@/features/workspace";

export const metadata: Metadata = { title: "Projects" };

export default function Page() {
  return <Workspace />;
}
