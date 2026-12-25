/** The one place where identifiers from the API become words. */

export const CAUSES: Record<string, { name: string; short: string }> = {
  intrinsic_difficulty: { name: "These cases are inherently hard to predict", short: "Inherently hard" },
  training_label_corruption: { name: "Training labels are wrong", short: "Wrong labels" },
  under_representation: { name: "Too few training examples", short: "Too few examples" },
  silent_feature_replacement: { name: "A feature arrives with replaced values", short: "Replaced values" },
  shortcut_dependence: { name: "The model relies on a shortcut", short: "Shortcut" },
  concept_change: { name: "The relationship has changed", short: "Changed relationship" },
  insufficient_capacity: { name: "The model is too simple", short: "Model too simple" },
  none_of_the_above: { name: "None of the listed causes", short: "None listed" },
};

/** Fixed order, so a cause keeps its colour and marker in every chart. */
export const CAUSE_ORDER = Object.keys(CAUSES);

const COMPOUND = " + ";

export function causeName(id: string): string {
  if (!id.includes(COMPOUND)) return CAUSES[id]?.name ?? words(id);
  const [first, ...rest] = id.split(COMPOUND).map(causeName);
  return [first, ...rest.map(lowerFirst)].join(", and ");
}

export function causeShort(id: string): string {
  if (!id.includes(COMPOUND)) return CAUSES[id]?.short ?? words(id);
  const [first, ...rest] = id.split(COMPOUND).map(causeShort);
  return [first, ...rest.map(lowerFirst)].join(" + ");
}

interface ExperimentWords {
  name: string;
  short: string;
  /** What the outcome number is. */
  measures: string;
  /** Rates are analysed on an arcsine scale and shown as percentages. */
  scale: "rate" | "reduction" | "raw";
}

export const EXPERIMENTS: Record<string, ExperimentWords> = {
  bootstrap_refit: {
    name: "Retrain on a resample (placebo)", short: "Placebo retrain",
    measures: "Fall in slice error", scale: "reduction",
  },
  train_holdout: {
    name: "Score held-out training rows", short: "Held-out rows",
    measures: "Error on held-out training rows", scale: "rate",
  },
  ablate_feature: {
    name: "Remove the most drifted feature", short: "Remove feature",
    measures: "Fall in slice error", scale: "reduction",
  },
  raise_capacity: {
    name: "Retrain with a larger model", short: "Larger model",
    measures: "Fall in slice error", scale: "reduction",
  },
  prune_suspect: {
    name: "Retrain without disputed labels", short: "Drop disputed labels",
    measures: "Fall in slice error", scale: "reduction",
  },
  refit_deploy: {
    name: "Retrain the slice on deployment rows", short: "Use deployment rows",
    measures: "Fall in slice error", scale: "reduction",
  },
  audit_labels: {
    name: "Label training rows again", short: "Label again",
    measures: "Share of labels found wrong", scale: "rate",
  },
  remeasure: {
    name: "Measure deployment features again", short: "Measure again",
    measures: "Share of rows with a changed value", scale: "rate",
  },
  acquire_train: {
    name: "Collect new training rows", short: "Collect rows",
    measures: "Fall in slice error", scale: "reduction",
  },
  obs_deploy_error: {
    name: "Error in the slice", short: "Slice error",
    measures: "Observed before any experiment", scale: "raw",
  },
  obs_log_mass_ratio: {
    name: "How common the slice is in training against deployment", short: "Slice frequency",
    measures: "Log ratio, observed before any experiment", scale: "raw",
  },
  obs_association_drift: {
    name: "Largest change in a feature's link to the label", short: "Changed link",
    measures: "Standard deviations, observed before any experiment", scale: "raw",
  },
};

export function experimentName(id: string): string {
  return EXPERIMENTS[id]?.name ?? words(id);
}

/** What a person has to supply, and why it separates explanations. */
export const MEASUREMENTS: Record<string, { need: string; why: string; how: string; file: string }> = {
  audit_labels: {
    need: "Independent labels for training rows",
    why: "If the training labels in this slice are wrong, fresh labels will often disagree with the recorded ones. If another cause is at work, they will mostly agree.",
    how: "Give the rows to someone who can decide the correct label without seeing the recorded one. The template leaves the recorded labels out on purpose.",
    file: "Fill in the empty label column. Keep every row_id.",
  },
  remeasure: {
    need: "Feature values measured again for deployment rows",
    why: "If a feature is being silently replaced before it reaches the model, fresh values will differ from the recorded ones. If another cause is at work, they will match.",
    how: "Look the rows up at their original source, not in the system that feeds the model.",
    file: "Fill in the empty feature columns. The recorded values are alongside for reference. Keep every row_id.",
  },
  acquire_train: {
    need: "New training rows from inside the slice",
    why: "If the slice fails because training had too few examples, more of them will lower the error. If the labels or the relationship are at fault, more rows of the same kind will not help.",
    how: "Collect rows the same way the training data was collected. At least 90% must fall inside the slice.",
    file: "Use the same columns as the training file. The template shows a few example rows.",
  },
};

export const VERDICTS: Record<string, { title: string; short: string; settle: string }> = {
  supported: {
    title: "One cause is supported", short: "Cause supported",
    settle: "",
  },
  unresolved_not_identifiable_with_available_experiments: {
    title: "The available experiments cannot tell the remaining causes apart",
    short: "Cannot be separated",
    settle: "This is a result, not an error: more of the same experiments would not change it. It takes evidence this investigation did not have.",
  },
  unresolved_budget_exhausted: {
    title: "The budget ran out before the causes could be told apart",
    short: "Budget ran out",
    settle: "A new investigation of the same slice with a larger budget could settle it.",
  },
  unresolved_no_listed_cause_fits: {
    title: "No listed cause fits the evidence",
    short: "No listed cause fits",
    settle: "Look for a cause outside the list. The comparison below shows where every explanation missed.",
  },
};

export const REPAIRS: Record<string, string> = {
  use_deployment_slice: "Train the slice on deployment rows",
  collect_slice_rows: "Add more rows from the slice",
  prune_suspect_labels: "Remove rows with suspect labels",
  upweight_slice: "Give the slice more weight",
  drop_suspect_feature: "Remove the suspect feature",
  raise_capacity: "Use a larger model",
  tune_hyperparameters: "Tune the settings",
};
export const repairName = (id: string) => REPAIRS[id] ?? words(id);

export const REPAIR_CATEGORIES: Record<string, string> = {
  data: "Changes the data", training: "Changes the training", feature: "Changes the features",
  model: "Changes the model",
};

export const DECISIONS: Record<string, { title: string; meaning: string }> = {
  accept: {
    title: "Accepted",
    meaning: "The slice improved on data no earlier step had seen, and no audited group was harmed beyond the margin.",
  },
  reject: {
    title: "Rejected",
    meaning: "The repair does measurable harm. It cannot be adopted.",
  },
  inconclusive: {
    title: "Not proven",
    meaning: "The verification data neither shows a safe improvement nor shows harm. It cannot be adopted.",
  },
};

export type Tone = "good" | "active" | "waiting" | "bad" | "quiet";

export const STATUS: Record<string, { label: string; tone: Tone }> = {
  processing: { label: "Processing", tone: "active" },
  ready: { label: "Ready", tone: "good" },
  failed: { label: "Failed", tone: "bad" },
  cancelled: { label: "Cancelled", tone: "quiet" },
  discovering: { label: "Finding slices", tone: "active" },
  slices_ready: { label: "Choose a slice", tone: "waiting" },
  no_failure_found: { label: "No failing slice found", tone: "good" },
  queued: { label: "Queued", tone: "active" },
  running: { label: "Running", tone: "active" },
  awaiting_measurement: { label: "Needs a measurement", tone: "waiting" },
  completed: { label: "Completed", tone: "good" },
  succeeded: { label: "Finished", tone: "good" },
  open: { label: "Open", tone: "waiting" },
  submitted: { label: "Submitted", tone: "good" },
  declined: { label: "Declined", tone: "quiet" },
};

export const JOBS: Record<string, string> = {
  profile_dataset: "Checking and profiling a dataset",
  train_model: "Training and scoring a model",
  evaluate_model: "Evaluating a model",
  discover: "Finding failing slices",
  investigate: "Testing explanations",
  rank_repairs: "Ranking repairs",
  verify_repair: "Verifying a repair",
  monitor_batch: "Comparing a batch with its reference",
};

export function stageName(stage: string | undefined): string {
  if (!stage) return "Starting";
  const known: Record<string, string> = {
    "cross-validating": "Cross-validating the model",
    "simulating single causes": "Simulating what each cause would look like in this data",
    "simulating compound causes": "No single cause fits, so simulating pairs of causes",
  };
  if (known[stage]) return known[stage];
  const run = /^running (\w+)$/.exec(stage);
  return run ? `Running: ${lowerFirst(experimentName(run[1]))}` : upperFirst(stage);
}

export const FAMILIES: Record<string, string> = {
  gradient_boosting: "Gradient boosting", random_forest: "Random forest",
  logistic_regression: "Logistic regression", pytorch_mlp: "Neural network (PyTorch)",
  seasonal_naive: "Repeat last season", ridge_lags: "Ridge regression on past values",
  boosted_lags: "Gradient boosting on past values",
};
export const familyName = (id: string) => FAMILIES[id] ?? words(id);

export const SETTINGS: Record<string, string> = {
  max_iter: "Boosting rounds", max_leaf_nodes: "Leaves per tree", learning_rate: "Learning rate",
  max_bins: "Histogram bins", min_samples_leaf: "Minimum rows per leaf",
  n_estimators: "Number of trees", max_depth: "Maximum depth", c: "Inverse regularisation (C)",
  hidden: "Units per layer", layers: "Hidden layers", epochs: "Passes over the data",
  weight_decay: "Weight decay", batch_size: "Batch size",
};
export const settingName = (id: string) => SETTINGS[id] ?? words(id);

export const MODEL_KINDS: Record<string, string> = {
  recipe: "Trained here", predictions: "External predictions", forecast: "Forecaster",
  repaired: "Repaired version",
};

export const MODEL_USES: Record<string, string> = {
  evaluate: "evaluate on other datasets", discover: "find failing slices",
  diagnose: "test explanations", repair: "verify repairs", monitor: "monitor new batches",
  backtest: "backtest",
};

export const DATASET_KINDS: Record<string, string> = { tabular: "Table", timeseries: "Time series" };
export const COLUMN_TYPES: Record<string, string> = {
  numeric: "Number", boolean: "Yes or no", categorical: "Category", text: "Free text", empty: "Empty",
};

export const ALERTS: Record<string, string> = {
  drift: "Drift", missingness: "Missing values", performance: "Performance",
};
export const SEVERITY: Record<string, string> = { warning: "Warning", critical: "Critical" };

export const SUPPORT: Record<string, string> = {
  full: "Full", partial: "Partial", predictions_only: "Predictions only",
};

export const BELIEF: Record<string, string> = {
  favoured: "Favoured", rejected: "Rejected", unresolved: "Unresolved",
};

const ACTIONS: Record<string, string> = {
  "account.registered": "Account created", "account.login": "Signed in",
  "api_key.created": "API key created", "api_key.revoked": "API key revoked",
  "project.created": "Project created", "project.demo_created": "Demo project created",
  "project.deleted": "Project deleted", "dataset.uploaded": "Dataset uploaded",
  "dataset.deleted": "Dataset deleted", "model.registered": "Model registered",
  "model.evaluated": "Model evaluated", "job.cancelled": "Job cancelled",
  "investigation.created": "Investigation created", "investigation.started": "Investigation started",
  "investigation.retried": "Investigation retried", "measurement.submitted": "Measurement submitted",
  "measurement.declined": "Measurement declined",
  "measurement.demo_answer": "Demo measurement filled in", "repair.ranked": "Repairs ranked",
  "repair.verified": "Repair verification started", "repair.adopted": "Repair adopted",
  "monitor.created": "Monitor created", "monitor.batch_added": "Batch added",
  "alert.acknowledged": "Alert acknowledged",
};
export const actionName = (id: string) => ACTIONS[id] ?? upperFirst(words(id.replaceAll(".", " ")));

export function words(id: string): string {
  return upperFirst(id.replaceAll("_", " "));
}
export const upperFirst = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);
export const lowerFirst = (s: string) => (s ? s[0].toLowerCase() + s.slice(1) : s);
