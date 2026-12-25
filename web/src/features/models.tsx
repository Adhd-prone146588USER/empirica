"use client";
import { useQueries } from "@tanstack/react-query";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useMemo, useState, type FormEvent } from "react";
import { Figure } from "@/charts/figure";
import { CalibrationChart, Confusion, ForecastChart, RocChart, ScoreChart, type NamedReport } from "@/charts/model-charts";
import { BarPlot, IntervalPlot } from "@/charts/plots";
import { Button, Empty, ErrorNote, Facts, Field, LinkButton, Load, Loading, Notice, PageHead, Section, StatusMark, Time } from "@/components/ui";
import { api } from "@/lib/api";
import { familyName, MODEL_KINDS, MODEL_USES, repairName, settingName } from "@/lib/dictionary";
import { compact, fixed, integer, list, percent, plural } from "@/lib/format";
import { isBacktest, type BacktestReport, type Capabilities, type ClassificationReport, type Dataset, type Evaluation, type Model, type ModelDetail } from "@/lib/payloads";
import { evaluationsQuery, isBusy, useCapabilities, useDataset, useDatasets, useEvaluations, useModel, useModels, useSend } from "@/lib/queries";

const versionName = (m: { name: string; version: number }) => `${m.name} v${m.version}`;

function describe(m: Model): string {
  const s = m.spec.base ?? m.spec;
  if (m.kind === "repaired") return `${familyName(String(s.learner?.family ?? ""))}, repaired: ${repairName(m.spec.repair ?? "").toLowerCase()}`;
  if (m.kind === "recipe") return familyName(String(s.learner?.family ?? ""));
  if (m.kind === "forecast") return familyName(s.forecaster?.family ?? "");
  return `Column ${s.probability_column ?? ""}`;
}

/* ---------- List ---------- */

export function ModelList({ pid }: { pid: string }) {
  const models = useModels(pid);
  const root = `/projects/${pid}/models`;
  return (
    <>
      <PageHead title="Models" actions={<><LinkButton href={`${root}/compare`}>Compare</LinkButton><LinkButton kind="primary" href={`${root}/new`}>Register model</LinkButton></>}>
        Each model is a recipe trained here, a column of outside predictions, or a forecaster. Model files are never accepted, because loading one can run code.
      </PageHead>
      <Section title="Registered" note={models.data ? plural(models.data.length, "version") : undefined}>
        <Load query={models} what="Loading models">{(rows) => rows.length ? (
          <div className="scroll"><table>
            <thead><tr><th>Name</th><th>Status</th><th>Kind</th><th>Recipe</th><th className="num">Error rate</th><th className="num">ROC AUC</th><th>Registered</th></tr></thead>
            <tbody>{rows.map((m) => (
              <tr key={m.id}><th scope="row"><Link href={`${root}/${m.id}`}>{m.name}</Link> <span className="fine">v{m.version}</span>{m.error && <p className="fine cell-note">{m.error}</p>}</th>
                <td><StatusMark status={m.status} /></td><td>{MODEL_KINDS[m.kind]}</td><td>{describe(m)}</td>
                <td className="num">{percent(m.error_rate)}</td><td className="num">{fixed(m.auc)}</td><td className="nowrap"><Time iso={m.created_at} /></td></tr>
            ))}</tbody>
          </table></div>
        ) : (
          <Empty title="No models yet" action={<LinkButton kind="primary" href={`${root}/new`}>Register model</LinkButton>}>
            <p>Register the recipe of the model you want to understand. Empirica retrains it to run experiments, so it needs the settings, not the file.</p>
          </Empty>
        )}</Load>
      </Section>
    </>
  );
}

/* ---------- Register ---------- */

type Kind = "recipe" | "predictions" | "forecast";
const KINDS: [Kind, string, string][] = [
  ["recipe", "Train here", "Supports everything: failures, causes, repairs and monitoring."],
  ["predictions", "Bring predictions", "Scores from any model, as a column in your datasets. Finds failures and monitors, but cannot test causes."],
  ["forecast", "Forecast a time series", "Backtested on its dataset. Finds periods that fail."],
];

export function ModelForm({ pid }: { pid: string }) {
  const capabilities = useCapabilities();
  const datasets = useDatasets(pid);
  const [kind, setKind] = useState<Kind>("recipe");
  return (
    <>
      <PageHead title="Register model" crumbs={[{ href: `/projects/${pid}/models`, label: "Models" }]} />
      <Section title="Kind of model">
        <fieldset><legend className="sr">Kind of model</legend>
          {KINDS.map(([k, label, note]) => (
            <label key={k} className="choice"><input type="radio" name="model-kind" checked={kind === k} onChange={() => setKind(k)} /><span>{label}<small>{note}</small></span></label>
          ))}
        </fieldset>
      </Section>
      <Section title="Description">
        <Load query={capabilities}>{(c) => (
          <Load query={datasets}>{(rows) => {
            const ready = rows.filter((d) => d.status === "ready");
            if (kind === "recipe") return <RecipeForm pid={pid} capabilities={c} datasets={ready.filter((d) => d.kind === "tabular")} />;
            if (kind === "forecast") return <ForecastForm pid={pid} datasets={ready.filter((d) => d.kind === "timeseries")} />;
            return <PredictionsForm pid={pid} datasets={ready.filter((d) => d.kind === "tabular")} />;
          }}</Load>
        )}</Load>
      </Section>
    </>
  );
}

function useRegister(pid: string) {
  const router = useRouter();
  return useSend<Record<string, unknown>, Model>((json) => ({ path: `/projects/${pid}/models`, json }), (m) => router.push(`/projects/${pid}/models/${m.id}`));
}

function NeedsData({ pid, series }: { pid: string; series?: boolean }) {
  return (
    <Empty title={series ? "No time series is ready" : "No table is ready"} action={<LinkButton href={`/projects/${pid}/datasets/new`}>Upload dataset</LinkButton>}>
      <p>{series ? "Upload a CSV file with one row per period." : "Upload the training data first."}</p>
    </Empty>
  );
}

function DatasetSelect({ label, hint, value, onChange, datasets }: { label: string; hint?: string; value: string; onChange: (id: string) => void; datasets: Dataset[] }) {
  return (
    <Field label={label} hint={hint}>{(ids) => (
      <select {...ids} value={value} onChange={(e) => onChange(e.target.value)} required>
        <option value="">Choose a dataset</option>
        {datasets.map((d) => <option key={d.id} value={d.id}>{versionName(d)}</option>)}
      </select>
    )}</Field>
  );
}

function ColumnSelect({ label, hint, value, onChange, columns, none = "Choose a column" }: { label: string; hint?: string; value: string; onChange: (v: string) => void; columns: string[]; none?: string }) {
  return (
    <Field label={label} hint={hint}>{(ids) => (
      <select {...ids} value={value} onChange={(e) => onChange(e.target.value)} disabled={!columns.length}>
        <option value="">{none}</option>{columns.map((c) => <option key={c}>{c}</option>)}
      </select>
    )}</Field>
  );
}

function RecipeForm({ pid, capabilities, datasets }: { pid: string; capabilities: Capabilities; datasets: Dataset[] }) {
  const register = useRegister(pid);
  const [name, setName] = useState("");
  const [training, setTraining] = useState("");
  const [targetChoice, setTarget] = useState<string | null>(null);
  const [positive, setPositive] = useState("");
  const [without, setWithout] = useState<string[]>([]);
  const first = Object.entries(capabilities.model_families).find(([, on]) => on)?.[0] ?? "";
  const [family, setFamily] = useState(first);
  const [edits, setEdits] = useState<Record<string, string>>({});
  const detail = useDataset(training || null);
  const columns = detail.data?.profile?.columns ?? [];
  const target = targetChoice ?? detail.data?.target ?? "";
  const defaults = Object.entries(capabilities.family_defaults[family] ?? {}).filter(([k]) => k !== "family");
  const values = Object.fromEntries(defaults.map(([k, v]) => [k, edits[k] ?? String(v)]));
  const invalid = defaults.filter(([k]) => values[k].trim() === "" || !Number.isFinite(Number(values[k]))).map(([k]) => k);
  const features = columns.map((c) => c.name).filter((c) => c !== target && !without.includes(c));
  if (!datasets.length) return <NeedsData pid={pid} />;
  function submit(e: FormEvent) {
    e.preventDefault();
    register.mutate({
      kind: "recipe", name, training_dataset_id: training, target, positive: positive.trim() || null,
      features: without.length ? features : null,
      learner: { family, ...Object.fromEntries(defaults.map(([k]) => [k, Number(values[k])])) },
    });
  }
  return (
    <form className="form wide" onSubmit={submit}>
      <div className="form-grid">
        <Field label="Name" hint="An existing name adds a version.">{(ids) => <input {...ids} value={name} maxLength={120} required onChange={(e) => setName(e.target.value)} />}</Field>
        <DatasetSelect label="Training data" value={training} datasets={datasets} onChange={(id) => { setTraining(id); setTarget(null); setWithout([]); }} />
        <ColumnSelect label="Target column" hint="Must have exactly two values." value={target} columns={columns.map((c) => c.name)} onChange={setTarget} />
        <Field label="Positive value" hint="Optional. By default, the later of the two values.">{(ids) => <input {...ids} value={positive} onChange={(e) => setPositive(e.target.value)} />}</Field>
      </div>
      <fieldset><legend>Model family</legend>
        <div className="choices">{Object.entries(capabilities.model_families).map(([f, on]) => (
          <label key={f} className="choice"><input type="radio" name="family" checked={family === f} disabled={!on} onChange={() => { setFamily(f); setEdits({}); }} /><span className={on ? undefined : "quiet-text"}>{familyName(f)}{!on && <small>Not installed on this server</small>}</span></label>
        ))}</div>
      </fieldset>
      <fieldset><legend>Settings</legend>
        <div className="form-grid">{defaults.map(([k, v]) => (
          <Field key={k} label={settingName(k)} hint={`Default ${v}`} error={invalid.includes(k) ? "Enter a number." : null}>{(ids) => <input {...ids} inputMode="decimal" value={values[k]} onChange={(e) => setEdits({ ...edits, [k]: e.target.value })} />}</Field>
        ))}</div>
      </fieldset>
      {columns.length > 0 && target && (
        <fieldset><legend>Features, {features.length} of {columns.length - 1}</legend>
          <div className="choices">{columns.filter((c) => c.name !== target).map((c) => (
            <label key={c.name} className="choice"><input type="checkbox" checked={!without.includes(c.name)} onChange={(e) => setWithout(e.target.checked ? without.filter((x) => x !== c.name) : [...without, c.name])} /><span>{c.name}</span></label>
          ))}</div>
        </fieldset>
      )}
      {detail.error && <ErrorNote error={detail.error} />}
      {register.error && <ErrorNote error={register.error} title="The model was not registered" />}
      <div><Button type="submit" kind="primary" busy={register.isPending || register.isSuccess} disabled={!name.trim() || !training || !target || !features.length || invalid.length > 0}>Register and train</Button></div>
    </form>
  );
}

function PredictionsForm({ pid, datasets }: { pid: string; datasets: Dataset[] }) {
  const register = useRegister(pid);
  const [name, setName] = useState("");
  const [example, setExample] = useState("");
  const [target, setTarget] = useState("");
  const [positive, setPositive] = useState("");
  const [probability, setProbability] = useState("");
  const detail = useDataset(example || null);
  const columns = detail.data?.profile?.columns.map((c) => c.name) ?? [];
  if (!datasets.length) return <NeedsData pid={pid} />;
  return (
    <form className="form wide" onSubmit={(e) => { e.preventDefault(); register.mutate({ kind: "predictions", name, target, positive: positive.trim() || null, probability_column: probability }); }}>
      <div className="form-grid">
        <Field label="Name">{(ids) => <input {...ids} value={name} maxLength={120} required onChange={(e) => setName(e.target.value)} />}</Field>
        <DatasetSelect label="Dataset to read columns from" hint="Every dataset you evaluate needs the same columns." value={example} datasets={datasets} onChange={(id) => { setExample(id); setTarget(""); setProbability(""); }} />
        <ColumnSelect label="Target column" hint="The true outcome." value={target} columns={columns} onChange={setTarget} />
        <ColumnSelect label="Probability column" hint="Predicted probability of the positive value, between 0 and 1." value={probability} columns={columns.filter((c) => c !== target)} onChange={setProbability} />
        <Field label="Positive value" hint="Optional.">{(ids) => <input {...ids} value={positive} onChange={(e) => setPositive(e.target.value)} />}</Field>
      </div>
      <p className="hint">All other columns are searched for groups that fail. Add metadata such as source, length or device to make that useful.</p>
      {register.error && <ErrorNote error={register.error} title="The model was not registered" />}
      <div><Button type="submit" kind="primary" busy={register.isPending || register.isSuccess} disabled={!name.trim() || !target || !probability}>Register predictions</Button></div>
    </form>
  );
}

function ForecastForm({ pid, datasets }: { pid: string; datasets: Dataset[] }) {
  const register = useRegister(pid);
  const [name, setName] = useState("");
  const [training, setTraining] = useState("");
  const [time, setTime] = useState("");
  const [value, setValue] = useState("");
  const [family, setFamily] = useState("ridge_lags");
  const [numbers, setNumbers] = useState({ horizon: "7", season: "7", folds: "6" });
  const detail = useDataset(training || null);
  const columns = detail.data?.profile?.columns.map((c) => c.name) ?? [];
  const limits = { horizon: ["Periods ahead", 1, 365], season: ["Periods in a season", 1, 366], folds: ["Backtest windows", 2, 50] } as const;
  const bad = (k: keyof typeof limits) => { const v = Number(numbers[k]); return !Number.isInteger(v) || v < limits[k][1] || v > limits[k][2]; };
  if (!datasets.length) return <NeedsData pid={pid} series />;
  return (
    <form className="form wide" onSubmit={(e) => {
      e.preventDefault();
      register.mutate({ kind: "forecast", name, training_dataset_id: training, time_column: time, value_column: value,
        forecaster: { family, horizon: Number(numbers.horizon), season: Number(numbers.season), folds: Number(numbers.folds) } });
    }}>
      <div className="form-grid">
        <Field label="Name">{(ids) => <input {...ids} value={name} maxLength={120} required onChange={(e) => setName(e.target.value)} />}</Field>
        <DatasetSelect label="Time series" value={training} datasets={datasets} onChange={(id) => { setTraining(id); setTime(""); setValue(""); }} />
        <ColumnSelect label="Time column" value={time} columns={columns} onChange={setTime} />
        <ColumnSelect label="Value column" value={value} columns={columns.filter((c) => c !== time)} onChange={setValue} />
      </div>
      <fieldset><legend>Forecaster</legend><div className="choices">{["seasonal_naive", "ridge_lags", "boosted_lags"].map((f) => (
        <label key={f} className="choice"><input type="radio" name="forecaster" checked={family === f} onChange={() => setFamily(f)} /><span>{familyName(f)}</span></label>
      ))}</div></fieldset>
      <div className="form-grid">{(Object.keys(limits) as (keyof typeof limits)[]).map((k) => (
        <Field key={k} label={limits[k][0]} error={bad(k) ? `Enter a whole number from ${limits[k][1]} to ${limits[k][2]}.` : null}>{(ids) => <input {...ids} inputMode="numeric" value={numbers[k]} onChange={(e) => setNumbers({ ...numbers, [k]: e.target.value })} />}</Field>
      ))}</div>
      {register.error && <ErrorNote error={register.error} title="The model was not registered" />}
      <div><Button type="submit" kind="primary" busy={register.isPending || register.isSuccess} disabled={!name.trim() || !training || !time || !value || bad("horizon") || bad("season") || bad("folds")}>Register and backtest</Button></div>
    </form>
  );
}

/* ---------- Detail ---------- */

export function ModelView({ pid, id }: { pid: string; id: string }) {
  const model = useModel(id);
  const models = useModels(pid);
  const datasets = useDatasets(pid);
  const root = `/projects/${pid}`;
  return (
    <Load query={model} what="Loading model">{(m) => {
      const versions = models.data?.filter((x) => x.name === m.name) ?? [];
      const training = datasets.data?.find((d) => d.id === m.training_dataset_id);
      const base = m.spec.base ?? m.spec;
      const can = (use: string) => m.capabilities.includes(use);
      const positive = base.positive ? `${base.target} = ${base.positive}` : "positive";
      return (
        <>
          <PageHead title={m.name} crumbs={[{ href: `${root}/models`, label: "Models" }]} status={<StatusMark status={m.status} />}
            actions={m.status === "ready" && <>
              {versions.length > 1 && <LinkButton href={`${root}/models/compare?items=${versions.map((v) => `m:${v.id}`).join(",")}`}>Compare versions</LinkButton>}
              {can("discover") && <LinkButton kind="primary" href={`${root}/investigations/new?model=${m.id}`}>Investigate a failure</LinkButton>}
            </>}>
            {MODEL_KINDS[m.kind]}, version {m.version}. {describe(m)}. You can {list(m.capabilities.map((c) => MODEL_USES[c] ?? c))}.
          </PageHead>
          <Section title="Recipe" note={<Time iso={m.created_at} />}>
            <div className="stack-lg">
              <Facts items={[
                ...(training ? [["Training data", <Link key="t" href={`${root}/datasets/${training.id}`}>{versionName(training)}</Link>] as [string, React.ReactNode]] : []),
                ...(base.target ? [["Predicts", positive] as [string, string]] : []),
                ...(base.probability_column ? [["Probability column", base.probability_column] as [string, string]] : []),
                ...Object.entries(base.learner ?? {}).filter(([k]) => k !== "family").map(([k, v]) => [settingName(k), String(v)] as [string, string]),
                ...(base.forecaster ? [["Periods ahead", String(base.forecaster.horizon)], ["Season", String(base.forecaster.season)], ["Backtest windows", String(base.forecaster.folds)]] as [string, string][] : []),
              ]} />
              {base.features && <p className="fine">Features: {base.features.join(", ")}</p>}
              {m.kind === "repaired" && (
                <p>Made by the repair &quot;{repairName(m.spec.repair ?? "")}&quot; from <Link href={`${root}/models/${m.spec.base_model_id}`}>the original model</Link>. <Link href={`${root}/investigations/${m.spec.investigation_id}/repairs`}>See how it was verified</Link>.</p>
              )}
              {versions.length > 1 && <p>Versions: {versions.map((v, i) => <span key={v.id}>{i > 0 && ", "}{v.id === m.id ? <b>v{v.version} (this one)</b> : <Link href={`${root}/models/${v.id}`}>v{v.version}</Link>}</span>)}</p>}
            </div>
          </Section>
          {m.status === "processing" && <Section title="Performance"><Loading what={m.kind === "forecast" ? "Backtesting" : "Training and cross-validating"} /></Section>}
          {(m.status === "failed" || m.status === "cancelled") && <Section title="Performance"><Notice tone="bad" title={m.status === "failed" ? "The model could not be trained" : "Training was cancelled"}><p>{m.error ?? "No reason was recorded."}</p><LinkButton href={`${root}/models/new`}>Register a corrected model</LinkButton></Notice></Section>}
          {m.status === "ready" && isBacktest(m.metrics) && <Backtest report={m.metrics} model={m} />}
          {m.status === "ready" && m.metrics && !isBacktest(m.metrics) && <Report title="Performance" note={m.metrics.source ? `Measured by ${m.metrics.source}.` : undefined} report={m.metrics} positive={positive} />}
          {can("evaluate") && m.status === "ready" && <Evaluations pid={pid} model={m} datasets={datasets.data ?? []} positive={positive} />}
        </>
      );
    }}</Load>
  );
}

export function metricRows(r: ClassificationReport): [string, string, number | null, boolean][] {
  return [
    ["Error rate", `${percent(r.error_rate)} (${percent(r.error_rate_ci[0])} to ${percent(r.error_rate_ci[1])})`, r.error_rate, false],
    ["ROC AUC", fixed(r.auc), r.auc, true],
    ["Log loss", fixed(r.log_loss), r.log_loss, false],
    ["Brier score", fixed(r.brier), r.brier, false],
    ["Calibration error", fixed(r.calibration_error), r.calibration_error, false],
  ];
}

function Report({ title, note, report, positive }: { title: string; note?: string; report: ClassificationReport; positive: string }) {
  const item: NamedReport[] = [{ id: "this", name: "This model", report }];
  return (
    <>
      <Section title={title} note={note}>
        <Facts items={[...metricRows(report).map(([k, v]) => [k, v] as [string, string]), ["Rows", integer(report.n)], ["Positive rate", percent(report.positive_rate)]]} />
      </Section>
      <Section title="Ranking and calibration"><div className="two"><RocChart items={item} /><CalibrationChart items={item} /></div></Section>
      <Section title="Scores and errors"><div className="two"><ScoreChart report={report} positive={positive} /><Confusion report={report} positive={positive} /></div></Section>
      {report.error_by_feature && report.error_by_feature.length > 0 && <ErrorByFeature report={report} />}
      {report.importance && (
        <Section title="Feature importance" note="Rise in log loss when a feature is shuffled. It shows what the model uses, not what causes the outcome.">
          <BarPlot caption="Feature importance" labelHead="Feature" valueHead="Rise in log loss" rows={report.importance.map((f) => ({ key: f.feature, label: f.feature, value: f.importance, text: fixed(f.importance, 4) }))} />
        </Section>
      )}
    </>
  );
}

function ErrorByFeature({ report }: { report: ClassificationReport }) {
  const features = report.error_by_feature!;
  const [name, setName] = useState(features[0].feature);
  const f = features.find((x) => x.feature === name) ?? features[0];
  const high = Math.max(...features.flatMap((x) => x.groups.map((g) => g.high)));
  return (
    <Section title="Error by feature" note={<><p>Error rate across the range of one feature. The most uneven features are listed first.</p><p>Lines are 95% intervals.</p></>}>
      <div className="stack">
        <div className="narrow"><Field label="Feature">{(ids) => <select {...ids} value={f.feature} onChange={(e) => setName(e.target.value)}>{features.map((x) => <option key={x.feature}>{x.feature}</option>)}</select>}</Field></div>
        <IntervalPlot caption={`Error rate by ${f.feature}`} labelHead={f.feature} valueHead="Error" domain={[0, Math.min(1, high * 1.05)]} format={(v) => percent(v, 0)}
          references={[{ value: report.error_rate, label: `All rows ${percent(report.error_rate)}` }]}
          extra={{ head: "95% interval, rows", cell: (r) => <span className="nowrap">{percent(r.low)} to {percent(r.high)}, {integer(r.n)}</span> }}
          rows={f.groups.map((g) => ({ key: String(g.from), label: g.from === g.to ? compact(g.from) : `${compact(g.from)} to ${compact(g.to)}`, value: g.error, low: g.low, high: g.high, n: g.n, text: percent(g.error) }))} />
      </div>
    </Section>
  );
}

function Backtest({ report, model }: { report: BacktestReport; model: ModelDetail }) {
  const day = (iso: string) => new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
  return (
    <>
      <Section title="Performance" note={`Rolling-origin backtest over ${plural(report.folds, "window")}. Each forecast uses only earlier values.`}>
        <Facts items={[["Mean absolute error", compact(report.mae)], ["Root mean squared error", compact(report.rmse)],
          ["Error against repeating last season", `${fixed(report.mase, 2)} times`], ["Forecast values", integer(report.actual.length)]]} />
      </Section>
      <Section title="Actual and predicted"><ForecastChart report={report} value={model.spec.value_column ?? "Value"} /></Section>
      <Section title="Failing periods" note="Found with a scan over all windows, calibrated so that a steady series rarely triggers one.">
        {report.failing_periods.length ? (
          <div className="scroll"><table><thead><tr><th>From</th><th>To</th><th className="num">Error inside</th><th className="num">Error elsewhere</th><th className="num">p</th></tr></thead>
            <tbody>{report.failing_periods.map((p) => <tr key={p.start}><th scope="row">{day(p.from)}</th><td>{day(p.to)}</td><td className="num">{compact(p.error)}</td><td className="num">{compact(p.error_elsewhere)}</td><td className="num">{fixed(p.p_value)}</td></tr>)}</tbody></table></div>
        ) : <p>No period has significantly higher error than the rest.</p>}
      </Section>
      <Section title="Error by horizon">
        <Figure title="Mean absolute error by periods ahead">
          <BarPlot caption="Mean absolute error by periods ahead" labelHead="Periods ahead" valueHead="Mean absolute error" rows={report.mae_by_horizon.map((v, i) => ({ key: String(i), label: String(i + 1), value: v, text: compact(v) }))} />
        </Figure>
      </Section>
    </>
  );
}

function Evaluations({ pid, model, datasets, positive }: { pid: string; model: ModelDetail; datasets: Dataset[]; positive: string }) {
  const evaluations = useEvaluations(model.id);
  const [dataset, setDataset] = useState("");
  const [open, setOpen] = useState<string | null>(null);
  const run = useSend<void, Evaluation>(() => ({ path: `/models/${model.id}/evaluations`, json: { dataset_id: dataset } }), () => setDataset(""));
  const done = new Set(evaluations.data?.filter((e) => e.status === "ready" || isBusy(e.status)).map((e) => e.dataset_id));
  const options = datasets.filter((d) => d.kind === "tabular" && d.status === "ready" && !done.has(d.id));
  const ready = evaluations.data?.filter((e) => e.result) ?? [];
  const shown = ready.find((e) => e.id === open);
  const compare = [...(model.metrics ? [`m:${model.id}`] : []), ...ready.map((e) => `e:${model.id}:${e.id}`)];
  return (
    <>
      <Section title="Other datasets" note="Scores this model on other labelled data."
        actions={compare.length > 1 && <Link href={`/projects/${pid}/models/compare?items=${compare.join(",")}`}>Compare side by side</Link>}>
        <div className="stack-lg">
          <Load query={evaluations}>{(rows) => rows.length ? (
            <div className="scroll"><table>
              <thead><tr><th>Dataset</th><th>Status</th><th className="num">Error rate</th><th className="num">ROC AUC</th><th className="num">Calibration error</th><th className="num">Rows</th><th /></tr></thead>
              <tbody aria-live="polite">{rows.map((e) => (
                <tr key={e.id}><th scope="row">{e.dataset_name}{e.result?.source && <p className="fine cell-note">Measured on {e.result.source}.</p>}{e.error && <p className="fine cell-note">{e.error}</p>}</th><td><StatusMark status={e.status} /></td>
                  <td className="num">{percent(e.result?.error_rate)}</td><td className="num">{fixed(e.result?.auc)}</td><td className="num">{fixed(e.result?.calibration_error)}</td><td className="num">{integer(e.result?.n)}</td>
                  <td>{e.result && <Button kind="text" aria-expanded={open === e.id} onClick={() => setOpen(open === e.id ? null : e.id)}>{open === e.id ? "Hide charts" : "Show charts"}<span className="sr"> for {e.dataset_name}</span></Button>}</td></tr>
              ))}</tbody></table></div>
          ) : <p className="quiet-text">Not evaluated on any other dataset yet.</p>}</Load>
          {options.length > 0 && (
            <form className="inline-form" onSubmit={(e) => { e.preventDefault(); run.mutate(); }}>
              <DatasetSelect label="Evaluate on" value={dataset} onChange={setDataset} datasets={options} />
              <Button type="submit" busy={run.isPending} disabled={!dataset}>Evaluate</Button>
            </form>
          )}
          {run.error && <ErrorNote error={run.error} />}
        </div>
      </Section>
      {shown?.result && <Report title={`On ${shown.dataset_name}`} report={shown.result} positive={positive} />}
    </>
  );
}

/* ---------- Side by side ---------- */

interface Choice { key: string; name: string; source: string; report: ClassificationReport }
const MOST = 4;

export function ModelCompare({ pid }: { pid: string }) {
  const params = useSearchParams();
  const router = useRouter();
  const models = useModels(pid);
  const usable = models.data?.filter((m) => m.kind !== "forecast" && m.status === "ready") ?? [];
  return (
    <>
      <PageHead title="Compare models" crumbs={[{ href: `/projects/${pid}/models`, label: "Models" }]}>
        Up to {MOST} results side by side. Results from different data are not directly comparable, so evaluate models on the same dataset first.
      </PageHead>
      <Load query={models}>{() => usable.length
        ? <Comparison key={usable.map((m) => m.id).join()} models={usable} chosen={(params.get("items") ?? "").split(",").filter(Boolean)}
          choose={(items) => router.replace(`/projects/${pid}/models/compare?items=${items.join(",")}`, { scroll: false })} />
        : <Section title="Results"><Empty title="Nothing to compare yet" action={<LinkButton href={`/projects/${pid}/models/new`}>Register model</LinkButton>}><p>Register at least one classification model.</p></Empty></Section>}</Load>
    </>
  );
}

function Comparison({ models, chosen, choose }: { models: Model[]; chosen: string[]; choose: (keys: string[]) => void }) {
  const evaluations = useQueries({ queries: models.map((m) => evaluationsQuery(m.id)) });
  const details = useQueries({ queries: models.map((m) => ({ queryKey: ["model", m.id], queryFn: ({ signal }: { signal: AbortSignal }) => api<ModelDetail>(`/models/${m.id}`, { signal }) })) });
  const failed = [...evaluations, ...details].find((q) => q.error);
  const loading = [...evaluations, ...details].some((q) => q.isPending);
  const choices = useMemo<Choice[]>(() => models.flatMap((m, i) => {
    const own = details[i].data?.metrics;
    return [
      ...(own && !isBacktest(own) ? [{ key: `m:${m.id}`, name: `${versionName(m)}, registered result`, source: own.source ?? "", report: own }] : []),
      ...(evaluations[i].data ?? []).filter((e) => e.result).map((e) => ({ key: `e:${m.id}:${e.id}`, name: `${versionName(m)} on ${e.dataset_name}`, source: e.dataset_name, report: e.result! })),
    ];
  }), [models, details, evaluations]);
  if (failed?.error) return <ErrorNote error={failed.error} retry={() => failed.refetch()} />;
  if (loading) return <Loading what="Loading results" />;
  const picked = chosen.map((k) => choices.find((c) => c.key === k)).filter((c): c is Choice => !!c).slice(0, MOST);
  const items: NamedReport[] = picked.map((c) => ({ id: c.key, name: c.name, report: c.report }));
  const mixed = new Set(picked.map((c) => c.source)).size > 1;
  const rows = picked.map((c) => metricRows(c.report));
  return (
    <>
      <Section title="Results to compare" note={`${picked.length} of ${MOST} chosen.`}>
        <fieldset><legend className="sr">Results to compare</legend>
          {choices.map((c) => {
            const on = picked.includes(c);
            return <label key={c.key} className="choice"><input type="checkbox" checked={on} disabled={!on && picked.length >= MOST} onChange={() => choose(on ? picked.filter((p) => p !== c).map((p) => p.key) : [...picked.map((p) => p.key), c.key])} /><span>{c.name}{c.key.startsWith("m:") && <small>{c.source}</small>}</span></label>;
          })}
        </fieldset>
      </Section>
      {picked.length < 2 ? <Section title="Comparison"><p>Choose at least two results.</p></Section> : (
        <>
          <Section title="Metrics" note="The best value in each row is in bold.">
            <div className="stack">
              {mixed && <Notice tone="waiting"><p>These results come from different data. Part of any difference may be the data, not the model.</p></Notice>}
              <div className="scroll"><table>
                <thead><tr><th>Metric</th>{picked.map((c) => <th key={c.key} className="wide-cell">{c.name}</th>)}</tr></thead>
                <tbody>
                  {rows[0].map(([metric, , , higher], r) => {
                    const values = rows.map((x) => x[r][2]).filter((v): v is number => v !== null);
                    const best = higher ? Math.max(...values) : Math.min(...values);
                    return <tr key={metric}><th scope="row">{metric}</th>{rows.map((x, i) => <td key={picked[i].key}>{x[r][2] === best ? <b>{x[r][1]}<span className="sr"> (best)</span></b> : x[r][1]}</td>)}</tr>;
                  })}
                  <tr><th scope="row">Rows</th>{picked.map((c) => <td key={c.key}>{integer(c.report.n)}</td>)}</tr>
                  <tr><th scope="row">Positive rate</th>{picked.map((c) => <td key={c.key}>{percent(c.report.positive_rate)}</td>)}</tr>
                </tbody></table></div>
            </div>
          </Section>
          <Section title="Curves"><div className="two"><RocChart items={items} /><CalibrationChart items={items} /></div></Section>
        </>
      )}
    </>
  );
}
