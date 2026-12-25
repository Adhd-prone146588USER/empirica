/** Numbers, dates and small text conversions used everywhere. */

const MINUS = "\u2212";
const NONE = "n/a";

export function integer(value: number | null | undefined): string {
  return value == null ? NONE : value.toLocaleString("en-GB", { maximumFractionDigits: 0 });
}

export function fixed(value: number | null | undefined, digits = 3): string {
  if (value == null || !Number.isFinite(value)) return NONE;
  const text = value.toFixed(digits);
  return Number(text) === 0 ? text.replace("-", "") : text.replace("-", MINUS);
}

/** About `digits` significant figures, without exponents for ordinary magnitudes. */
export function compact(value: number | null | undefined, digits = 3): string {
  if (value == null || !Number.isFinite(value)) return NONE;
  if (value === 0) return "0";
  const size = Math.abs(value);
  if (size >= 1e6 || size < 1e-4) return value.toExponential(1).replace("-", MINUS);
  const decimals = Math.max(0, digits - 1 - Math.floor(Math.log10(size)));
  return value.toLocaleString("en-GB", { maximumFractionDigits: decimals }).replace("-", MINUS);
}

export function percent(value: number | null | undefined, digits = 1): string {
  return value == null || !Number.isFinite(value) ? NONE : `${fixed(100 * value, digits)}%`;
}

/** A difference between two rates, in percentage points, always signed. */
export function points(value: number | null | undefined, digits = 1): string {
  if (value == null || !Number.isFinite(value)) return NONE;
  const text = fixed(100 * value, digits);
  return `${Number(text.replace(MINUS, "-")) > 0 ? "+" : ""}${text} pts`;
}

export function pValue(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return NONE;
  return value < 0.001 ? "< 0.001" : value.toFixed(3);
}

/** A probability shown without pretending to certainty. */
export function probability(value: number): string {
  if (value < 0.005) return "< 1%";
  if (value > 0.995) return "> 99%";
  return `${Math.round(100 * value)}%`;
}

export function bits(value: number | null | undefined): string {
  return value == null ? NONE : `${value.toFixed(2)} bits`;
}

export function bytes(size: number): string {
  if (size < 1024) return `${size} B`;
  if (size < 1024 ** 2) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / 1024 ** 2).toFixed(1)} MB`;
}

export function duration(seconds: number | null | undefined): string {
  if (seconds == null) return NONE;
  if (seconds < 0.1) return "under 0.1 s";
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  const whole = Math.round(seconds);
  return `${Math.floor(whole / 60)} min ${whole % 60} s`;
}

export function dateTime(iso: string): string {
  return new Date(iso).toLocaleString("en-GB", {
    day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit",
  });
}

export function date(iso: string): string {
  return new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
}

/** "debt_ratio <= 0.326 AND age > 5" with real symbols. */
export function sliceText(description: string): string {
  return description.replaceAll("<=", "\u2264").replaceAll(">=", "\u2265").replaceAll(" AND ", " and ");
}

export function plural(count: number, one: string, many = `${one}s`): string {
  return `${integer(count)} ${count === 1 ? one : many}`;
}

export function list(items: string[], word = "and"): string {
  if (items.length < 2) return items.join("");
  return `${items.slice(0, -1).join(", ")} ${word} ${items[items.length - 1]}`;
}

/** pandas interval text "(1.5, 2.25]" as "1.5 to 2.25"; other labels unchanged. */
export function groupLabel(label: string): string {
  const match = /^[([](-?[\d.e+-]+), (-?[\d.e+-]+)[)\]]$/.exec(label);
  return match ? `${compact(Number(match[1]))} to ${compact(Number(match[2]))}` : label;
}

export function shortHash(hash: string): string {
  return hash.length > 14 ? `${hash.slice(0, 10)}\u2026` : hash;
}

export const upperFirstText = (text: string) => (text ? text[0].toUpperCase() + text.slice(1) : text);
