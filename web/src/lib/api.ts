/** One place that talks to the API: CSRF header, JSON, and errors in a single shape. */

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly requestId: string | null = null,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export interface RequestOptions {
  method?: "GET" | "POST" | "DELETE";
  json?: unknown;
  form?: FormData;
  signal?: AbortSignal;
}

const BASE = "/api/v1";

async function send(path: string, options: RequestOptions): Promise<Response> {
  const method = options.method ?? "GET";
  const headers: Record<string, string> = { accept: "application/json" };
  if (method !== "GET") headers["X-Requested-With"] = "empirica";
  let body: BodyInit | undefined;
  if (options.form) body = options.form;
  else if (options.json !== undefined) {
    headers["content-type"] = "application/json";
    body = JSON.stringify(options.json);
  }
  let response: Response;
  try {
    response = await fetch(BASE + path, {
      method, headers, body, signal: options.signal, credentials: "same-origin", cache: "no-store",
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError("The server could not be reached. Check your connection and try again.", 0);
  }
  if (!response.ok) throw await problem(response);
  return response;
}

async function problem(response: Response): Promise<ApiError> {
  let detail: string | null = null;
  let id = response.headers.get("x-request-id");
  try {
    const body: unknown = await response.json();
    if (body && typeof body === "object") {
      const { detail: d, request_id: r } = body as { detail?: unknown; request_id?: unknown };
      if (typeof d === "string") detail = d;
      if (typeof r === "string" && r) id = r;
    }
  } catch {
    // Not JSON: the proxy answered because the API is down.
  }
  const fallback = response.status >= 500
    ? "The API did not answer properly. It may be restarting."
    : `The request failed with status ${response.status}.`;
  return new ApiError(detail ? sentence(detail) : fallback, response.status, id);
}

/** The API writes fragments ("project not found"); show them as sentences. */
export function sentence(text: string): string {
  const trimmed = text.trim();
  if (!trimmed) return trimmed;
  const start = trimmed[0].toUpperCase() + trimmed.slice(1);
  return /[.!?]$/.test(start) ? start : `${start}.`;
}

export async function api<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const response = await send(path, options);
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

/** Fetch a file and hand it to the browser, so failures can be shown instead of saved. */
export async function download(path: string, fallbackName: string): Promise<void> {
  const response = await send(path, {});
  const named = /filename="([^"]+)"/.exec(response.headers.get("content-disposition") ?? "");
  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = url;
  link.download = named?.[1] ?? fallbackName;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

/** Only same-site paths may be used as a return address after signing in. */
export function safeReturnPath(value: string | null | undefined): string {
  if (!value?.startsWith("/")) return "/";
  // Resolve it exactly as the browser would: it drops tabs and newlines, so "/\t/host" is "//host".
  const url = new URL(value, "http://this.site");
  if (url.origin !== "http://this.site" || url.pathname.startsWith("//")) return "/";
  return url.pathname.startsWith("/sign-in") ? "/" : url.pathname + url.search + url.hash;
}
