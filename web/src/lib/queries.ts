"use client";
/** Every read and write the interface makes, with polling while work is in progress. */
import { useMutation, useQuery, useQueryClient, type QueryKey } from "@tanstack/react-query";
import { api, type ApiError, type RequestOptions } from "./api";
import type {
  Alert, ApiKey, Audit, Capabilities, Dataset, DatasetDetail, Evaluation, ExperimentListItem,
  Investigation, InvestigationDetail, Job, Model, ModelDetail, Monitor, MonitorDetail, Project,
  ProjectSummary, Repair, User,
} from "./payloads";

const FAST = 2000;
const SLOW = 15_000;
const busy = new Set(["processing", "queued", "running", "discovering"]);
export const isBusy = (status: string) => busy.has(status);
const listPoll = (rows: { status: string }[] | undefined) => (rows?.some((r) => isBusy(r.status)) ? FAST : false);

function useGet<T>(key: QueryKey, path: string | null, poll?: (data: T | undefined) => number | false) {
  return useQuery<T, ApiError>({
    queryKey: key,
    queryFn: ({ signal }) => api<T>(path!, { signal }),
    enabled: path !== null,
    refetchInterval: poll ? (q) => (q.state.status === "error" ? false : poll(q.state.data)) : false,
  });
}

export const useMe = () => useGet<User>(["me"], "/auth/me");
export const useCapabilities = () => useGet<Capabilities>(["capabilities"], "/capabilities");
export const useProjects = () => useGet<ProjectSummary[]>(["projects"], "/projects", () => SLOW);
export const useProject = (pid: string) => useGet<Project>(["project", pid], `/projects/${pid}`);
export const useKeys = () => useGet<ApiKey[]>(["keys"], "/api-keys");
export const useAudit = () => useGet<Audit[]>(["audit"], "/audit?limit=100");
export const useDatasets = (pid: string) =>
  useGet<Dataset[]>(["project", pid, "datasets"], `/projects/${pid}/datasets`, listPoll);
export const useDataset = (id: string | null) =>
  useGet<DatasetDetail>(["dataset", id], id && `/datasets/${id}`, (d) => (d && isBusy(d.status) ? FAST : false));
export const useModels = (pid: string) =>
  useGet<Model[]>(["project", pid, "models"], `/projects/${pid}/models`, listPoll);
export const useModel = (id: string) =>
  useGet<ModelDetail>(["model", id], `/models/${id}`, (d) => (d && isBusy(d.status) ? FAST : false));
export const evaluationsQuery = (id: string) => ({
  queryKey: ["model", id, "evaluations"] as QueryKey,
  queryFn: ({ signal }: { signal: AbortSignal }) => api<Evaluation[]>(`/models/${id}/evaluations`, { signal }),
});
export const useEvaluations = (id: string) =>
  useGet<Evaluation[]>(["model", id, "evaluations"], `/models/${id}/evaluations`, listPoll);
export const useJobs = (pid: string) =>
  useGet<Job[]>(["project", pid, "jobs"], `/projects/${pid}/jobs?limit=50`, (rows) => listPoll(rows) || SLOW);
export const useInvestigations = (pid: string) =>
  useGet<Investigation[]>(["project", pid, "investigations"], `/projects/${pid}/investigations`, listPoll);
export const useInvestigation = (id: string | null) =>
  useGet<InvestigationDetail>(["investigation", id], id && `/investigations/${id}`,
    (d) => (d && isBusy(d.status) ? FAST : false));
export const useRepairs = (id: string | null) =>
  useGet<Repair[]>(["investigation", id, "repairs"], id && `/investigations/${id}/repairs`, listPoll);
export const useExperiments = (pid: string) =>
  useGet<ExperimentListItem[]>(["project", pid, "experiments"], `/projects/${pid}/experiments?limit=1000`);
export const useMonitors = (pid: string) =>
  useGet<Monitor[]>(["project", pid, "monitors"], `/projects/${pid}/monitors`);
export const useMonitor = (id: string) =>
  useGet<MonitorDetail>(["monitor", id], `/monitors/${id}`, (d) => listPoll(d?.batches));
export const useAlerts = (pid: string) =>
  useGet<Alert[]>(["project", pid, "alerts"], `/projects/${pid}/alerts`);

/**
 * A write. On success the parts of the cache it could have changed are refetched; server state is
 * small and local, so refetching everything visible is simpler than patching.
 */
export function useSend<Input = void, Output = unknown>(
  build: (input: Input) => { path: string } & RequestOptions,
  done?: (output: Output, input: Input) => void,
) {
  const client = useQueryClient();
  return useMutation<Output, ApiError, Input>({
    mutationFn: (input) => {
      const { path, ...options } = build(input);
      return api<Output>(path, { method: "POST", ...options });
    },
    onSuccess: (output, input) => {
      void client.invalidateQueries({ predicate: (q) => q.queryKey[0] !== "capabilities" });
      done?.(output, input);
    },
  });
}
