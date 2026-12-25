import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Workbench } from "@/features/investigations/workbench";
import type { InvestigationDetail, ModelDetail } from "@/lib/payloads";
import abstainedJson from "./fixtures/abstained.json";
import awaitingJson from "./fixtures/awaiting.json";
import modelJson from "./fixtures/model.json";
import supportedJson from "./fixtures/supported.json";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }) }));

const supported = supportedJson as unknown as InvestigationDetail;
const abstained = abstainedJson as unknown as InvestigationDetail;
const awaiting = awaitingJson as unknown as InvestigationDetail;
const model = { ...modelJson, id: supported.model_id } as unknown as ModelDetail;

const calls: { method: string; path: string; body: unknown }[] = [];
let refuse: string | null = null;

beforeEach(() => {
  calls.length = 0;
  refuse = null;
  vi.stubGlobal("fetch", vi.fn(async (path: string, init: RequestInit = {}) => {
    const method = init.method ?? "GET";
    calls.push({ method, path, body: init.body });
    if (method !== "GET" && refuse) return new Response(JSON.stringify({ detail: refuse, request_id: "r-42" }), { status: 429 });
    const data = path.endsWith("/models") ? [model]
      : path.endsWith("/capabilities") ? { experiments: [], limits: { max_upload_mb: 50 } }
        : /datasets$|repairs$/.test(path) ? [] : {};
    return new Response(JSON.stringify(data), { status: 200 });
  }));
});

const show = (d: InvestigationDetail) => render(
  <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><Workbench pid="p" d={d} /></QueryClientProvider>,
);
const region = (name: string) => within(screen.getByRole("region", { name }));

describe("workbench", () => {
  it("states a supported cause with its conditions", async () => {
    show(supported);
    const verdict = region("Verdict");
    expect(verdict.getByText("Training labels are wrong")).toBeInTheDocument();
    expect(verdict.getByText(/This holds only if/)).toBeInTheDocument();
    expect(verdict.getByText(/not proof/)).toBeInTheDocument();
    expect(verdict.getByText("Budget: 6 of 20 spent")).toBeInTheDocument();
    expect(region("Predicted and observed").getByText(/Observed/).closest("span.flag")).toHaveTextContent("Observed 66.7%");
    expect(region("Record").getByText("Intact")).toBeInTheDocument();
    await waitFor(() => expect(region("Lineage").getByRole("group", { name: /Lineage of/ })).toBeInTheDocument());
  });

  it("presents an abstention as a result, with what would settle it", () => {
    show(abstained);
    const verdict = region("Verdict");
    expect(verdict.getByText(/cannot tell the remaining causes apart/)).toBeInTheDocument();
    expect(verdict.getByText(/This is a result, not an error/)).toBeInTheDocument();
    expect(verdict.getByText("Training labels are wrong")).toBeInTheDocument();
    expect(verdict.getByText("The relationship has changed")).toBeInTheDocument();
    const settle = verdict.getByText("Label training rows again").closest("li")!;
    expect(settle).toHaveTextContent("Expected information: 0.83 bits");
    expect(screen.queryByRole("alert")).toBeNull();
    expect(region("Experiment log").getAllByRole("heading", { level: 3 })).toHaveLength(3);
  });

  it("says when no listed cause fits", () => {
    const c = abstained.conclusion!;
    show({ ...abstained, conclusion: { ...c, verdict: "unresolved_no_listed_cause_fits", missing_tests: [], withheld_bits: {} } });
    expect(region("Verdict").getByText("No listed cause fits the evidence")).toBeInTheDocument();
    expect(region("Verdict").getByText(new RegExp(c.suspect_feature_name))).toBeInTheDocument();
  });

  it("warns when the ledger was altered", () => {
    show({ ...supported, ledger_intact: false });
    expect(screen.getByText(/Do not rely on this result/)).toBeInTheDocument();
  });

  it("asks for a measurement, and answers a demo", async () => {
    show(awaiting);
    const panel = region("Measurement needed");
    expect(panel.getByText("60 rows")).toBeInTheDocument();
    expect(panel.getByText(/fresh labels will often disagree/)).toBeInTheDocument();
    expect(panel.getByRole("button", { name: "Upload answer" })).toBeDisabled();
    await userEvent.click(panel.getByRole("button", { name: "Use the demo answer" }));
    expect(calls.find((c) => c.method === "POST")?.path).toBe(`/api/v1/measurements/${awaiting.measurements[0].id}/demo-answer`);
  });

  it("shows why the last answer was rejected", () => {
    show({ ...awaiting, error: "row_id values must be unique" });
    expect(region("Measurement needed").getByRole("alert")).toHaveTextContent("Row_id values must be unique");
  });

  it("checks an answer file before sending it", async () => {
    show(awaiting);
    const input = document.querySelector<HTMLInputElement>("#answer")!;
    await userEvent.upload(input, new File(["defaulted\n1\n"], "a.csv", { type: "text/csv" }));
    expect(await screen.findByText(/needs the row number column/)).toBeInTheDocument();
    await userEvent.upload(input, new File(["row_id,defaulted\n1,0\n"], "b.csv", { type: "text/csv" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Upload answer" })).toBeEnabled());
  });

  it("confirms before going on without a measurement", async () => {
    show(awaiting);
    await userEvent.click(screen.getByRole("button", { name: "Nobody can supply this" }));
    expect(calls.some((c) => c.method === "POST")).toBe(false);
    await userEvent.click(screen.getByRole("button", { name: "Go on without it" }));
    expect(calls.find((c) => c.method === "POST")?.path).toMatch(/decline$/);
  });

  it("offers another run after a failure, and shows a refusal with its request id", async () => {
    refuse = "limit of 4 active jobs reached";
    show({ ...supported, status: "failed", error: "stopped after 900 seconds", conclusion: null, experiments: [] });
    expect(screen.getByText("stopped after 900 seconds")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Run again" }));
    expect(await screen.findByText("r-42")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Limit of 4 active jobs reached.");
  });

  it("shows live progress that can be cancelled", async () => {
    const job = { ...supported.job!, status: "running" as const, progress: { stage: "simulating single causes", done: 3, total: 7 } };
    show({ ...supported, status: "running", conclusion: null, experiments: [], job });
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "3");
    expect(screen.getByText(/3 of 7/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(calls.find((c) => c.method === "POST")?.path).toBe(`/api/v1/jobs/${job.id}/cancel`);
  });

  it("starts with the chosen slice, budget and limits", async () => {
    show({ ...supported, status: "slices_ready", slice_index: null, conclusion: null, experiments: [] });
    expect(screen.getAllByRole("radio")[0]).toBeChecked();
    const budget = screen.getByLabelText("Budget");
    await userEvent.clear(budget);
    await userEvent.type(budget, "500");
    expect(screen.getByRole("button", { name: "Test the causes" })).toBeDisabled();
    await userEvent.clear(budget);
    await userEvent.type(budget, "12");
    await userEvent.click(screen.getByRole("checkbox", { name: /measured again/ }));
    await userEvent.click(screen.getByRole("button", { name: "Test the causes" }));
    expect(JSON.parse(calls.find((c) => c.method === "POST")!.body as string)).toEqual({ slice_index: 0, budget: 12, unavailable: ["remeasure"], use_history: false, seed: 0 });
  });

  it("treats finding no failure as a result", () => {
    show({ ...supported, status: "no_failure_found", slice_index: null, conclusion: null, experiments: [], discovery: { overall_error: 0.2, findings: [] } });
    expect(screen.getByText("No group of rows was confirmed to fail")).toBeInTheDocument();
    expect(screen.getByText(/does not prove/)).toBeInTheDocument();
  });
});
