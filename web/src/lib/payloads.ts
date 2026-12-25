/**
 * Shapes of the result dictionaries that OpenAPI describes only as objects.
 * Sources: src/empirica_server/tasks.py, src/empirica/{metrics,tabular,timeseries,monitoring}.py.
 */
import type { components } from "./schema";

type S = components["schemas"];

/* Datasets */
export interface TargetRate { group: string; n: number; rate: number; low: number; high: number }
export interface ColumnProfile {
  name: string;
  type: "numeric" | "boolean" | "categorical" | "text" | "empty";
  missing: number;
  missing_rate: number;
  distinct: number;
  mean?: number | null;
  std?: number | null;
  /** 0, 5, 25, 50, 75, 95 and 100 %. */
  quantiles?: number[];
  histogram?: { edges: number[]; counts: number[] };
  top?: { value: string; count: number }[];
  target_by_group?: TargetRate[];
}
export interface DatasetProfile {
  rows: number;
  columns: ColumnProfile[];
  target: string | null;
  duplicate_rows: number;
  target_rate: number | null;
}

/* Models */
export interface ReliabilityBin {
  bin_low: number; bin_high: number; n: number; predicted: number; observed: number;
  low: number; high: number;
}
export interface ErrorGroup { from: number; to: number; n: number; error: number; low: number; high: number }
export interface ClassificationReport {
  n: number;
  positive_rate: number;
  error_rate: number;
  error_rate_ci: [number, number];
  accuracy: number;
  auc: number | null;
  log_loss: number;
  brier: number;
  calibration_error: number;
  confusion: { tp: number; tn: number; fp: number; fn: number };
  reliability: ReliabilityBin[];
  score_histogram: { edges: number[]; negative: number[]; positive: number[] };
  roc?: { fpr: number[]; tpr: number[] };
  error_by_feature?: { feature: string; groups: ErrorGroup[]; unevenness: number }[];
  importance?: { feature: string; importance: number }[];
  encoded_features?: { name: string; source: string; kind: string }[];
  source?: string;
}
export interface FailingPeriod {
  start: number; stop: number; p_value: number; error: number; error_elsewhere: number;
  from: string; to: string;
}
export interface BacktestReport {
  index: number[]; time: string[]; actual: number[]; predicted: number[]; horizon: number[];
  mae: number; rmse: number; mase: number; folds: number; mae_by_horizon: number[];
  failing_periods: FailingPeriod[];
}
export interface ModelSpec {
  learner?: Record<string, string | number>;
  target?: string;
  positive?: string | null;
  features?: string[] | null;
  probability_column?: string;
  time_column?: string;
  value_column?: string;
  forecaster?: { family: string; horizon: number; season: number; folds: number };
  base?: ModelSpec;
  base_model_id?: string;
  repair?: string;
  repair_id?: string;
  investigation_id?: string;
}

/* Investigations */
export interface Finding {
  conditions: { feature: number; op: string; threshold: number }[];
  description: string;
  search_lift: number;
  lift: number;
  lift_low: number;
  error: number;
  n: number;
  p_value: number;
  p_adjusted: number;
  confirmed: boolean;
}
export interface Discovery { overall_error: number; findings: Finding[] }
export interface Cause {
  cause: string;
  probability: number;
  claim: string;
  /** Posterior predictive p-value: how plausible the data are if this cause were true. */
  fits: number;
  credible: boolean;
  rejected: boolean;
  predictions: Record<string, string>;
}
export interface LandscapeRow {
  experiment: string;
  observed: number | null;
  cost: number;
  predictions: { cause: string; mean: number; sd: number }[];
}
export interface Conclusion {
  verdict: string;
  reason: string;
  leading: string;
  supported: boolean;
  claim: string | null;
  advice: string[];
  causes: Cause[];
  missing_tests: { rival: string; experiments: string[] }[];
  withheld_bits: Record<string, number>;
  remaining_bits: number;
  spent: number;
  budget: number;
  stages: number;
  landscape: LandscapeRow[];
  observations: Record<string, number>;
  suspect_feature: number;
  suspect_feature_name: string;
  engine_id: string;
  ledger_head: string;
  relevant_repairs: string[];
}
export interface ExperimentRecord {
  experiment_id: string;
  investigation_id: string;
  sequence: number;
  experiment: string;
  hypotheses_tested: string[];
  intervention: string;
  control: string;
  dataset_version: string;
  learner: Record<string, string | number>;
  seed: number;
  code_version: string;
  status: string;
  outcome: number | null;
  ci_low: number | null;
  ci_high: number | null;
  n: number;
  detail: Record<string, number>;
  expected_bits: Record<string, number>;
  posterior_before: Record<string, number>;
  posterior_after: Record<string, number>;
  hypothesis_status: Record<string, string>;
  interpretation: string;
  cost: number;
  model_fits: number;
}
export interface InvestigationConfig {
  budget?: number; unavailable?: string[]; use_history?: boolean; seed?: number;
}

/* Repairs */
export interface RepairCandidate {
  repair: string; slice_gain: number; slice_gain_low: number; outside_change: number;
  score: number; relevant: boolean; category: string; description: string;
}
export interface RepairRanking { candidates: RepairCandidate[] }
export interface RepairGroup {
  group: string; label: string; n: number; error_before: number; error_after: number;
  change: number; low: number; high: number;
}
export interface RepairVerification {
  repair: string;
  decision: "accept" | "reject" | "inconclusive";
  reasons: string[];
  target: RepairGroup;
  groups: RepairGroup[];
  worst_group_before: number;
  worst_group_after: number;
  ece_before: number;
  ece_after: number;
  noisy_error_before: number;
  noisy_error_after: number;
  alpha: number;
  category: string;
  description: string;
  before: ClassificationReport;
  after: ClassificationReport;
}

/* Monitoring */
export interface DriftRow {
  feature: string; psi: number; q_value: number; reference_mean: number; batch_mean: number;
  drifted: boolean;
}
export interface PerformanceRow {
  group: string; n: number; error: number; reference_error: number; change: number;
  p_value: number; degraded: boolean;
}
export interface BatchResult {
  n: number;
  drift: DriftRow[];
  performance: PerformanceRow[];
  alerts: { kind: string; severity: string; subject: string; message: string }[];
  labelled: boolean;
}

/* Capabilities */
export interface ExperimentInfo {
  name: string; intervention: string; control: string; cost: number;
  kind: "error_reduction" | "rate"; needs_people: boolean;
}

/* API objects with their dictionaries typed. */
type Typed<T, U> = Omit<T, keyof U> & U;
export type User = S["UserOut"];
export type ApiKey = S["ApiKeyOut"];
export type ApiKeyCreated = S["ApiKeyCreated"];
export type Project = S["ProjectOut"];
export type ProjectSummary = S["ProjectSummary"];
export type Dataset = S["DatasetOut"];
export type DatasetDetail = Typed<S["DatasetDetail"], { profile: DatasetProfile | null }>;
export type Model = Typed<S["ModelOut"], { spec: ModelSpec }>;
export type ModelDetail = Typed<S["ModelDetail"], {
  spec: ModelSpec; metrics: ClassificationReport | BacktestReport | null;
}>;
export type Evaluation = Typed<S["EvaluationOut"], { result: ClassificationReport | null }>;
export type Job = Typed<S["JobOut"], {
  progress: { stage?: string; done?: number; total?: number } | null;
}>;
export type Investigation = Typed<S["InvestigationOut"], { config: InvestigationConfig }>;
export type Measurement = S["MeasurementOut"];
export type Experiment = Typed<S["ExperimentOut"], { record: ExperimentRecord }>;
export type ExperimentListItem = Typed<S["ExperimentListItem"], { record: ExperimentRecord }>;
export type InvestigationDetail = Typed<S["InvestigationDetail"], {
  config: InvestigationConfig;
  discovery: Discovery | null;
  conclusion: Conclusion | null;
  experiments: Experiment[];
  job: Job | null;
}>;
export type Repair = Typed<S["RepairOut"], {
  result: RepairRanking | RepairVerification | null;
}>;
export type Monitor = S["MonitorOut"];
export type Batch = Typed<S["BatchOut"], { result: BatchResult | null }>;
export type Alert = S["AlertOut"];
export type MonitorDetail = Typed<S["MonitorDetail"], { batches: Batch[] }>;
export type Audit = S["AuditOut"];
export type Capabilities = Typed<S["Capabilities"], { experiments: ExperimentInfo[] }>;

export function isBacktest(m: ClassificationReport | BacktestReport | null): m is BacktestReport {
  return m !== null && "mae" in m;
}
export function verification(r: Repair): RepairVerification | null {
  return r.result && "decision" in r.result ? r.result : null;
}
export function ranking(r: Repair): RepairRanking | null {
  return r.result && "candidates" in r.result ? r.result : null;
}
