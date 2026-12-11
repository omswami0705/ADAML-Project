/** Turns saved inspection records into readable summaries for the Developer Console. */
import { lazy, Suspense, useState, type ReactNode } from "react";
import type { Snapshot as WorkflowSnapshot, Candidate } from "../services/workflows";

const Chart = lazy(() => import("./RecordedChart"));
type RecordData = Record<string, unknown>;
type Event = { timestamp: string; event_type: string; agent_id: string; message?: string; payload?: RecordData };
type Attempt = { execution_id: string; evidence: Record<string, RecordData> };
type Artifact = { id: string; reference: string; producer: string; fields?: string[]; consumers: { agent: string }[] };
type Check = { id: string; name?: string; status: string };
type Decision = { id: string; question: string; response?: RecordData };
export type Inspection = Partial<Omit<WorkflowSnapshot, "state" | "timeline" | "dspm">> & {
  state?: WorkflowSnapshot["state"] & { interactions?: Decision[]; data?: {
    correction_history?: {
      iteration: number; detected_by: string; responsible_agent: string; status: string;
      issue: { code: string; error: string; candidate_failures?: string;
        candidates?: { model: string; score?: number; status: string }[] }; planned_stages: string[];
      executions: { agent: string; status: string; execution_id: string }[];
    }[];
  } };
  timeline?: Event[]; communications?: Event[]; decisions?: Event[]; state_history?: Event[];
  agents?: Record<string, Attempt[]>; artifacts?: Artifact[];
  dspm?: { candidates?: Candidate[] };
  experiments?: { system: string; total: number; completed: number; controlled_total: number; controlled_completed: number }[];
};

export function readable(value: unknown): string {
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value === "number") return String(value);
  if (typeof value !== "string" || !value) return "Unavailable";
  const text = value.replaceAll("_", " ");
  return text[0].toUpperCase() + text.slice(1);
}

function compact(value: unknown): string {
  if (Array.isArray(value)) return value.length ? value.map(compact).join(", ") : "None";
  if (value && typeof value === "object") return Object.keys(value).map(readable).join(", ") || "None";
  return readable(value);
}

function eventText(event: Event): string {
  const { event_type: kind, payload } = event;
  if (kind.endsWith("agent.started")) return "Started work";
  if (kind.endsWith("agent.finished")) return readable(payload?.status ?? "Finished");
  if (kind.endsWith("interaction.answered")) return payload?.approved ? "User approved a decision" : "User declined a decision";
  if (kind.endsWith("communication.recorded")) return "Shared " + readable(payload?.field).toLowerCase();
  if (kind.endsWith("artifact.registered")) return "Saved a step output";
  if (kind.endsWith("state.changed")) return "Updated " + compact(Object.keys((payload?.changes ?? {}) as object)).toLowerCase();
  if (kind.endsWith("route")) return "Next step: " + readable(payload?.next);
  const names: Record<string, string> = { "tool.started": "Started a tool", "tool.completed": "Finished using a tool", "tool.failed": "A tool failed" };
  return names[kind.replace(/^workflow\./, "")] ?? readable(kind.replace(/^workflow\./, "").replaceAll(".", " "));
}

export function EventSummary({ event }: { event: Event }) {
  return <><strong>{eventText(event)}</strong> · {readable(event.agent_id)}
    {event.timestamp && <small className="muted block"><time dateTime={event.timestamp}>{new Date(event.timestamp).toLocaleString()}</time></small>}
    {typeof event.payload?.error === "string" && <p>{event.payload.error}</p>}</>;
}

export function Fields({ entries }: { entries: [string, ReactNode][] }) {
  return <dl className="metrics-grid">{entries.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>;
}
export function Table({ columns, rows }: { columns: string[]; rows: ReactNode[][] }) {
  return rows.length ? <div className="overflow-auto"><table className="inspection-table">
    <thead><tr>{columns.map(name => <th key={name} scope="col">{name}</th>)}</tr></thead>
    <tbody>{rows.map((row, index) => <tr key={index}>{row.map((cell, column) => <td key={column}>{cell}</td>)}</tr>)}</tbody>
  </table></div> : <p className="muted">Nothing recorded yet.</p>;
}

function Agents({ data }: { data: Inspection }) {
  const [selection, select] = useState("");
  const names = Object.keys(data.agents ?? {});
  const name = names.includes(selection) ? selection : names[0];
  const attempts = data.agents?.[name] ?? [];
  return <><label>Agent <select value={name ?? ""} onChange={event => select(event.target.value)}>
    {names.map(id => <option key={id} value={id}>{readable(id)}</option>)}
  </select></label>
  <Table columns={["Attempt", "What it received", "What it did", "What it produced"]} rows={attempts.map(({ evidence }, i) => [
    i + 1, compact(evidence["input.json"]?.inputs ?? evidence["input.json"]),
    [readable(evidence["execution_statistics.json"]?.status), evidence["execution_statistics.json"]?.activity, evidence["execution_statistics.json"]?.error].filter(Boolean).join(" · "),
    compact(evidence["output.json"]?.updates ?? evidence["output.json"]),
  ])} /></>;
}

function Suitability({ data }: { data: Inspection }) {
  const candidates = data.dspm?.candidates ?? [];
  const [selection, select] = useState("");
  const chosen = data.state?.interactions?.filter(item => item.response?.candidate_id).at(-1)?.response?.candidate_id;
  const item = candidates.find(candidate => candidate.id === (selection || chosen)) ?? candidates[0];
  if (!item) return <p>No dataset recommendations were recorded for this run.</p>;
  const prediction = item.dspm_prediction;
  const contributions = Object.entries(prediction?.aggregated_contributions ?? {}).sort(([, a], [, b]) => Math.abs(b) - Math.abs(a));
  return <>
    <label>Dataset <select value={item.id} onChange={event => select(event.target.value)}>
      {candidates.map(candidate => <option key={candidate.id} value={candidate.id}>{candidate.metadata.name}</option>)}
    </select></label>
    <p><strong>{prediction ? "Dataset suitability: " + prediction.displayed_suitability_score.toFixed(2) + "/100" :
      item.preliminary_baseline?.score != null ? "Rule-based suitability: " + item.preliminary_baseline.score.toFixed(2) + "/100" : "Suitability score unavailable"}</strong>
      {prediction?.readiness === "experimental" && " · Experimental"}</p>
    {!!contributions.length && <>
      <Table columns={["Main factor", "Effect on score"]} rows={contributions.slice(0, 5).map(([name, value]) =>
        [readable(name), value === 0 ? "No change" : (value > 0 ? "Raised by " : "Lowered by ") + Math.abs(value).toFixed(2) + " points"])} />
      <details><summary>Full SHAP chart</summary><Suspense fallback={<p>Loading chart…</p>}>
        <Chart title="Effects on suitability score" names={contributions.map(([name]) => readable(name))} values={contributions.map(([, value]) => value)} />
      </Suspense></details>
    </>}
  </>;
}

const descriptions: Record<string, string> = {
  overview: "See the original goal and how the run ended.",
  communications: "Follow the information passed from one agent to another.",
  agents: "Choose an agent to see what it received and produced.",
  state_history: "See what ADAML currently knows about the project.",
  artifacts: "See who created each saved output and who used it.",
  decisions: "Review questions, your answers, and the steps that followed.",
  dspm: "See how each dataset scored for suitability.",
  training: "See the selected model and how it performed.",
  timeline: "Follow the recorded events in order.",
  replay: "Move through saved events one step at a time.",
};

export function InspectionSummary({ view, data }: { view: string; data: Inspection }) {
  const state = data.state?.data;
  const model = state?.selected_model?.algorithm;
  const corrections = state?.correction_history ?? [];
  const evaluation = data.training?.["evaluation_report.json"];
  const validation = data.training?.["pipeline_validation.json"];
  const comparison = data.training?.["model_comparison.json"];
  const pipelines = Array.isArray(comparison) ? comparison as {
    model: string; status: string; rank?: number; selected?: boolean; score?: number; duration_seconds?: number; checks?: Check[];
    resource_measurements?: { process_peak_working_set_bytes_so_far?: number };
    validation?: { resampling_adjusted_rand?: number[] };
    suitability?: { score: number; contributions?: Record<string, number>; components?: Record<string, number>; weights?: Record<string, number> }; corrections?: { result: string }[];
  }[] : [];
  const pipelineChecks = [...new Map(pipelines.flatMap(pipeline => (pipeline.checks ?? []).map(check => [check.id, check] as const))).values()];
  const savedCharts = data.training?.["visualizations.json"] as {
    precision_recall?: { name?: string; x: number[]; y: number[] }[];
    development_fold_comparison?: { model: string; training: number[]; validation: number[]; baseline: number[] }[];
    optimization_trials?: { model: string; trials: { number: number; score?: number | null }[] }[];
  } | undefined;
  const metrics = Object.entries((evaluation?.metrics ?? {}) as RecordData)
    .filter((entry): entry is [string, number] => typeof entry[1] === "number");
  const outcome = metrics.find(([key]) => key === "accuracy") ?? metrics[0];
  const displayMetric = (key: string, value: number) => ["accuracy", "balanced_accuracy"].includes(key)
    ? new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 2 }).format(value)
    : value.toLocaleString(undefined, { maximumFractionDigits: 4 });
  const detail = state?.dataset;
  const recordedName = data.training?.["dataset_profile.json"]?.name;
  const visuals = data.training?.["visualizations.json"];
  const series = (Array.isArray(visuals?.roc) ? visuals.roc.map(item => ({ ...item, mode: "lines" as const })) :
    Array.isArray(visuals?.projection) ? visuals.projection.map(item => ({ ...item, mode: "markers" as const })) :
    visuals?.actual_vs_predicted ? [{ ...visuals.actual_vs_predicted as object, mode: "markers" as const }] : [])
    .filter(item => Array.isArray(item.x) && Array.isArray(item.y));
  const interactions = data.state?.interactions ?? [];
  const decisions = data.decisions ?? [];
  return <section className="surface stack">
    <p className="muted">{descriptions[view]}</p>
    {view === "overview" && <>
      <p><strong>{readable(data.overview?.status)}</strong></p>
      <p>{data.overview?.prompt ?? "No project goal recorded."}</p>
      {model && <p>Selected {readable(model)}{outcome && (" · " + readable(outcome[0]) + " " + displayMetric(...outcome))}</p>}
      {data.overview?.error && <p>{data.overview.error}</p>}
    </>}
    {view === "communications" && <Table columns={["From", "To", "What was shared"]} rows={(data.communications ?? []).map(event =>
      [readable(event.payload?.sender), readable(event.payload?.receiver), readable(event.payload?.field)])} />}
    {view === "agents" && <Agents data={data} />}
    {view === "state_history" && <>
      <Fields entries={[["Task", readable(state?.requirements?.problem_type)], ["Dataset", String(recordedName ?? detail?.path.split(/[\\/]/).at(-1) ?? "Unavailable")],
        ["Column to predict", detail?.target ?? "None recorded"], ["Selected model", readable(model)]]} />
      <Table columns={["Agent", "Change"]} rows={(data.state_history ?? []).map(event =>
        [readable(event.agent_id), eventText(event)])} />
    </>}
    {view === "artifacts" && <Table columns={["Saved output", "Created by", "Used by"]} rows={(data.artifacts ?? []).map(item =>
      [item.fields?.length ? item.fields.map(readable).join(", ") : readable(item.reference.split("/").at(-1)?.replace(/\.json$/, "")),
        readable(item.producer), [...new Set(item.consumers.map(consumer => readable(consumer.agent)))].join(", ") || "No recorded use"])} />}
    {view === "decisions" && <Table columns={["What was asked", "What you chose", "What happened next"]} rows={interactions.map(item => {
      const index = decisions.findIndex(event => event.payload?.interaction_id === item.id);
      const next = index >= 0 ? decisions.slice(index + 1).find(event => event.event_type.endsWith("route")) : undefined;
      const answer = item.response;
      const choices = answer ? [answer.problem_type, answer.target, answer.search && "Search providers", answer.synthetic && "Use synthetic data",
        answer.candidate_id && "Use selected dataset", answer.dataset_id && "Use uploaded dataset"].filter(Boolean).map(readable) : [];
      return [item.question, answer?.approved ? choices.join(", ") || "Approved" : answer ? "Declined" : "No answer recorded",
        next ? readable(next.payload?.next) : "No next step recorded"];
    })} />}
    {view === "dspm" && <Suitability data={data} />}
    {view === "training" && <>
      <h3>{model ? readable(model) : "No selected model recorded"}</h3>
      {evaluation?.split === "holdout" && <p>Measured on held-out data.</p>}
      {validation && <p><strong>{readable(validation.decision)}</strong> · {String(validation.selection_reason ?? "Pipeline validation")}</p>}
      {pipelines.some(item => item.suitability) && <Table columns={["Pipeline", "Rank", "Validation", "Development metric", "Suitability / 100", "Time (s)", "Corrections"]} rows={pipelines.map(item =>
        [readable(item.model), item.rank ?? "—", readable(item.status), item.score?.toFixed(4) ?? "Unavailable", item.suitability?.score.toFixed(2) ?? "Unavailable",
          item.duration_seconds?.toFixed(2) ?? "Unavailable", item.corrections?.length ?? 0])} />}
      {pipelines.some(item => item.suitability) && <details><summary>Pipeline suitability chart</summary>
        <Suspense fallback={<p>Loading chart…</p>}><Chart title="Pipeline suitability out of 100"
          names={pipelines.filter(item => item.suitability).map(item => readable(item.model))}
          values={pipelines.flatMap(item => item.suitability ? [item.suitability.score] : [])} /></Suspense>
      </details>}
      {pipelines.some(item => item.suitability?.contributions) && <details>
        <summary>Suitability score breakdown</summary>
        {pipelines.filter(item => item.suitability?.contributions).map(item => <section key={item.model}>
          <h4>{readable(item.model)}</h4>
          <Table columns={["Component", "Normalized value", "Policy weight", "Points"]}
            rows={Object.entries(item.suitability?.contributions ?? {}).map(([key, points]) => [
              readable(key), item.suitability?.components?.[key]?.toFixed(4) ?? "Unavailable",
              item.suitability?.weights?.[key] === undefined ? "Unavailable" : (100 * item.suitability.weights[key]).toFixed(0) + "%",
              points.toFixed(2),
            ])} />
        </section>)}
      </details>}
      {pipelines.some(item => typeof item.duration_seconds === "number" && typeof item.score === "number") &&
        <details><summary>Development score and runtime</summary>
          <Suspense fallback={<p>Loading chart…</p>}><Chart title="Development metric versus training seconds"
            series={pipelines.flatMap(item => typeof item.duration_seconds === "number" && typeof item.score === "number"
              ? [{ name: readable(item.model), mode: "markers" as const, x: [item.duration_seconds], y: [item.score] }] : [])}
          /></Suspense>
        </details>}
      {pipelines.some(item => item.resource_measurements?.process_peak_working_set_bytes_so_far) && <details>
        <summary>Development score and memory</summary>
        <Suspense fallback={<p>Loading chart…</p>}><Chart title="Development metric versus worker peak MiB"
          series={pipelines.flatMap(item => {
            const bytes = item.resource_measurements?.process_peak_working_set_bytes_so_far;
            return typeof bytes === "number" && typeof item.score === "number"
              ? [{ name: readable(item.model), mode: "markers" as const, x: [bytes / (1024 * 1024)], y: [item.score] }] : [];
          })} /></Suspense>
      </details>}
      {pipelines.some(item => item.validation?.resampling_adjusted_rand?.length) && <details><summary>Clustering stability</summary>
        <Suspense fallback={<p>Loading chart…</p>}><Chart title="Agreement with the development fit"
          series={pipelines.flatMap(item => {
            const scores = item.validation?.resampling_adjusted_rand ?? [];
            return scores.length ? [{ name: readable(item.model), mode: "markers" as const,
              x: scores.map((_, index) => index + 1), y: scores }] : [];
          })} /></Suspense>
      </details>}
      {(savedCharts?.development_fold_comparison ?? []).map(folds => <details key={folds.model}>
        <summary>{readable(folds.model)} training, validation and baseline folds</summary>
        <Suspense fallback={<p>Loading chart…</p>}><Chart title={readable(folds.model) + " fold scores"}
          series={Object.entries({ Training: folds.training, Validation: folds.validation, Baseline: folds.baseline })
            .filter(([, scores]) => scores.length > 0)
            .map(([name, scores]) => ({ name, mode: "lines", x: scores.map((_, index) => index + 1), y: scores }))} /></Suspense>
      </details>)}
      {(savedCharts?.optimization_trials ?? []).map(model => {
        const trials = model.trials.filter((trial): trial is { number: number; score: number } => typeof trial.score === "number");
        return trials.length > 0 && <details key={model.model}><summary>{readable(model.model)} tuning trials</summary>
          <Suspense fallback={<p>Loading chart…</p>}><Chart title={readable(model.model) + " optimization history"}
            series={[{ mode: "markers", x: trials.map(trial => trial.number), y: trials.map(trial => trial.score) }]} /></Suspense>
        </details>;
      })}
      {Boolean(savedCharts?.precision_recall?.length) && <details><summary>Precision–recall curve</summary>
        <Suspense fallback={<p>Loading chart…</p>}><Chart title="Minority-class precision and recall"
          series={savedCharts?.precision_recall?.map(trace => ({ ...trace, mode: "lines" }))} /></Suspense>
      </details>}
      {pipelineChecks.length > 0 && <details><summary>Candidate validation results</summary>
        <Table columns={["Pipeline", ...pipelineChecks.map(check => check.name ?? readable(check.id))]}
          rows={pipelines.map(pipeline => [readable(pipeline.model), ...pipelineChecks.map(check => {
            const status = pipeline.checks?.find(item => item.id === check.id)?.status;
            return <span className={status === "FAIL" ? "text-rose-300" : status === "PASS" ? "text-emerald-300" : "muted"}
              key={check.id}>{readable(status)}</span>;
          })])} />
      </details>}
      {Boolean(data.experiments?.length) && <details><summary>Three-system study</summary>
        <Table columns={["System", "Completed workflows", "Completed fault cases"]} rows={(data.experiments ?? []).map(
          item => [item.system, item.completed + " / " + item.total, item.controlled_completed + " / " + item.controlled_total],
        )} />
        <Suspense fallback={<p>Loading chart…</p>}><Chart title="Completed controlled fault experiments"
          names={(data.experiments ?? []).map(item => "System " + item.system)}
          values={(data.experiments ?? []).map(item => item.controlled_completed)} /></Suspense>
      </details>}
      {corrections.length > 0 && <section aria-label="Pipeline corrections">
        <h3>Pipeline corrections</h3>
        {corrections.map(correction => <details key={correction.iteration}>
          <summary>{readable(correction.issue.code)} · {readable(correction.detected_by)} → {readable(correction.responsible_agent)} · {readable(correction.status)}</summary>
          <p>{correction.issue.error}</p>
          {correction.issue.candidate_failures && <p>{[...new Set(correction.issue.candidate_failures.split(/(?<=\.)\s+(?=EngineError:)/))]
            .map(message => message.replace(/^EngineError:\s*/, "")).join(" ")}</p>}
          {Boolean(correction.issue.candidates?.length) && <Table columns={["Pipeline", "Before correction", "Latest development score"]}
            rows={(correction.issue.candidates ?? []).map(item => [readable(item.model),
              item.score?.toFixed(4) ?? readable(item.status),
              pipelines.find(candidate => candidate.model === item.model)?.score?.toFixed(4) ?? "Unavailable",
            ])} />}
          <p aria-label="Correction route">{[correction.detected_by, ...correction.planned_stages].map(readable).join(" → ")}</p>
          <ol>{correction.executions.map(execution => <li key={execution.execution_id}>
            {readable(execution.agent)} · {readable(execution.status)}
          </li>)}</ol>
          <details><summary>Configuration, invalidated artifacts and execution evidence</summary>
            <pre>{JSON.stringify(correction, null, 2)}</pre>
          </details>
        </details>)}
      </section>}
      {validation && <details><summary>Pipeline validation evidence</summary><pre>{JSON.stringify(validation, null, 2)}</pre></details>}
      <Fields entries={metrics.slice(0, 3).map(([key, value]) => [readable(key), displayMetric(key, value)])} />
      {series.length > 0 && <Suspense fallback={<p>Loading chart…</p>}><Chart title={visuals?.roc ? "ROC curves" : visuals?.projection ? "Cluster projection" : "Actual versus predicted"} series={series} /></Suspense>}
      {data.training?.["model_comparison.json"] && <details><summary>Model comparison</summary>
        <pre>{JSON.stringify(data.training["model_comparison.json"], null, 2)}</pre>
      </details>}
    </>}
    {view === "timeline" && <ol className="feed">{data.timeline?.map((event, index) => <li key={index}><div><EventSummary event={event} /></div></li>)}</ol>}
  </section>;
}
