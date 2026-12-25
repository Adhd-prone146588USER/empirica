import type { GraphEdge, GraphNode } from "@/charts/geometry";
import { DECISIONS, experimentName, MODEL_KINDS, repairName, STATUS, VERDICTS } from "./dictionary";
import { formatOutcome } from "./evidence";
import { percent, plural } from "./format";
import { verification, type Dataset, type InvestigationDetail, type Model, type Repair } from "./payloads";

/** Everything one investigation came from and led to, as a layered graph. */
export function investigationLineage(input: {
  root: string; detail: InvestigationDetail; models: Model[]; datasets: Dataset[]; repairs: Repair[]; current: string;
}): { nodes: GraphNode[]; edges: GraphEdge[] } {
  const { root, detail: d, models, datasets, repairs, current } = input;
  const nodes: GraphNode[] = [], edges: GraphEdge[] = [];
  const add = (n: GraphNode) => { if (!nodes.some((x) => x.id === n.id)) nodes.push({ ...n, current: n.id === current }); };
  const dataset = (id: string | null, column: number, kind: string, to: string) => {
    if (!id) return;
    const found = datasets.find((x) => x.id === id);
    // One file can be both training and deployment data; it still appears once.
    add({ id, column, kind, label: found ? `${found.name} v${found.version}` : "Deleted dataset", detail: found?.n_rows ? plural(found.n_rows, "row") : "", href: found && `${root}/datasets/${id}` });
    edges.push({ from: id, to });
  };
  const model = models.find((m) => m.id === d.model_id);
  dataset(model?.training_dataset_id ?? null, 0, "Training data", d.model_id);
  add({
    id: d.model_id, column: 1, kind: model ? MODEL_KINDS[model.kind] : "Model", label: model ? `${model.name} v${model.version}` : "Deleted model",
    detail: model?.error_rate != null ? `Error ${percent(model.error_rate)}` : "", href: model && `${root}/models/${model.id}`,
  });
  // Beside the model, so its edge to the investigation crosses no other box.
  dataset(d.deployment_dataset_id, 1, "Deployment data", d.id);
  add({
    id: d.id, column: 2, kind: "Investigation", label: d.name,
    detail: d.verdict ? VERDICTS[d.verdict]?.short ?? d.verdict : STATUS[d.status]?.label ?? d.status, href: `${root}/investigations/${d.id}`,
  });
  edges.push({ from: d.model_id, to: d.id });
  for (const e of d.experiments) {
    add({
      id: e.id, column: 3, kind: `Experiment ${e.sequence + 1}`, label: experimentName(e.name),
      detail: e.record.outcome === null ? "Failed" : `Outcome ${formatOutcome(e.name, e.record.outcome)}`, href: `${root}/experiments/${e.id}`,
    });
    edges.push({ from: d.id, to: e.id });
  }
  const last = d.experiments[d.experiments.length - 1]?.id ?? d.id;
  for (const r of repairs.filter((x) => x.attempt > 0)) {
    const v = verification(r);
    add({ id: r.id, column: 4, kind: `Repair attempt ${r.attempt}`, label: repairName(r.name), detail: v ? DECISIONS[v.decision].title : STATUS[r.status].label, href: `${root}/investigations/${d.id}/repairs` });
    // Repairs rest on the whole ledger, whose head is the last experiment.
    edges.push({ from: last, to: r.id });
    const made = r.model_id ? models.find((m) => m.id === r.model_id) : undefined;
    if (made) {
      add({ id: made.id, column: 5, kind: "New model version", label: `${made.name} v${made.version}`, detail: made.error_rate != null ? `Error ${percent(made.error_rate)}` : "", href: `${root}/models/${made.id}` });
      edges.push({ from: r.id, to: made.id });
    }
  }
  return { nodes, edges };
}
