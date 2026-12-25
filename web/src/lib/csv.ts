/** Checks a CSV file in the browser, before anything is uploaded. */
import { bytes } from "./format";

export function checkFile(file: { name: string; size: number }, limitMb: number | null): string | null {
  if (!file.name.toLowerCase().endsWith(".csv")) return "Only .csv files are accepted. Export the table as CSV first.";
  if (file.size === 0) return "The file is empty.";
  if (limitMb !== null && file.size > limitMb * 1024 ** 2) {
    return `The file is ${bytes(file.size)}. The limit is ${limitMb} MB.`;
  }
  return null;
}

/** Split the first record of a CSV text, honouring quotes. */
export function parseHeader(text: string): string[] {
  const out: string[] = [];
  let cell = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { cell += c; i++; }
      else if (c === '"') quoted = false;
      else cell += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") { out.push(cell.trim()); cell = ""; }
    else if (c === "\n" || c === "\r") break;
    else cell += c;
  }
  out.push(cell.trim());
  return out;
}

export async function readHeader(file: File): Promise<{ columns: string[] } | { problem: string }> {
  const start = (await file.slice(0, 65_536).text()).replace(/^\uFEFF/, "");
  if (start.includes("\0")) return { problem: "The file is binary, not CSV text." };
  const columns = parseHeader(start);
  if (columns.some((c) => !c)) return { problem: "Every column needs a name in the first row." };
  if (new Set(columns).size < columns.length) return { problem: "Column names must be unique." };
  return { columns };
}
