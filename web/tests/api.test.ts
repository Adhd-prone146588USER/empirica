import { describe, expect, it, vi } from "vitest";
import { api, ApiError, safeReturnPath, sentence } from "@/lib/api";

function reply(body: unknown, init: ResponseInit = {}) {
  const fetch = vi.fn().mockResolvedValue(new Response(body === null ? null : typeof body === "string" ? body : JSON.stringify(body), init));
  vi.stubGlobal("fetch", fetch);
  return fetch;
}
const failure = (p: Promise<unknown>) => p.then(() => { throw new Error("should fail"); }, (e: ApiError) => e);

describe("api client", () => {
  it("sends the CSRF header with every write and not with reads", async () => {
    let fetch = reply({ ok: 1 });
    await api("/x", { method: "POST", json: { a: 1 } });
    expect(fetch.mock.calls[0][0]).toBe("/api/v1/x");
    expect(fetch.mock.calls[0][1]).toMatchObject({ method: "POST", body: '{"a":1}', headers: { "X-Requested-With": "empirica", "content-type": "application/json" } });
    fetch = reply(null, { status: 204 });
    expect(await api("/x", { method: "DELETE" })).toBeUndefined();
    expect(fetch.mock.calls[0][1].headers["X-Requested-With"]).toBe("empirica");
    fetch = reply({});
    await api("/x");
    expect(fetch.mock.calls[0][1].headers).not.toHaveProperty("X-Requested-With");
  });
  it("lets the browser set the type of a form upload", async () => {
    const fetch = reply({});
    await api("/x", { method: "POST", form: new FormData() });
    expect(fetch.mock.calls[0][1].headers).not.toHaveProperty("content-type");
  });
  it("keeps the server's explanation, status and request id", async () => {
    reply({ detail: "the model is not ready", request_id: "abc" }, { status: 409 });
    const e = await failure(api("/x"));
    expect(e).toBeInstanceOf(ApiError);
    expect(e).toMatchObject({ message: "The model is not ready.", status: 409, requestId: "abc" });
  });
  it("copes with an answer that is not JSON", async () => {
    reply("<html>bad gateway</html>", { status: 502, headers: { "x-request-id": "h1" } });
    expect(await failure(api("/x"))).toMatchObject({ status: 502, requestId: "h1", message: expect.stringMatching(/did not answer properly/) });
  });
  it("reports a lost connection", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    expect(await failure(api("/x"))).toMatchObject({ status: 0, message: expect.stringMatching(/could not be reached/) });
  });
  it("writes fragments as sentences", () => {
    expect(sentence("project not found")).toBe("Project not found.");
    expect(sentence("Done!")).toBe("Done!");
  });
  it("only returns to pages of this site after signing in", () => {
    expect(safeReturnPath("/projects/1?x=2")).toBe("/projects/1?x=2");
    for (const bad of [null, "https://evil.example", "//evil.example", "/\\evil.example", "/\t/evil.example/x", "/\n/evil.example", "/sign-in?next=/"]) expect(safeReturnPath(bad)).toBe("/");
  });
});
