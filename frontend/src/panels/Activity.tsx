/** Display real agent events, typed confirmation choices and recorded DSPM and ML results. */
import { lazy, Suspense, useEffect, useState } from "react";
import { Activity as ActivityIcon, Check, Cpu, FlaskConical, GitBranch, ListChecks } from "lucide-react";
import { label, type Candidate, type Evidence, type Pending, type Snapshot } from "../services/workflows";

import { ProjectExport } from "./ProjectExport";

const Chart = lazy(() => import("./RecordedChart"));
const AGENTS = [
  ["requirements", "Requirements"], ["resource_analysis", "Resources"], ["dataset", "Dataset"],
  ["data_engineering", "Data engineering"], ["model_selection", "Model selection"], ["training", "Training"],
  ["evaluation", "Evaluation"], ["development", "Development"],
];
const TASKS = ["binary_classification", "multiclass_classification", "regression", "clustering"];
const pretty = (number?: number | null) => number == null ? "Unknown" : number.toLocaleString();
const metricValues = (data: unknown) => Object.entries(data ?? {}).filter((entry): entry is [string, number] =>
  typeof entry[1] === "number" && Number.isFinite(entry[1]));

export function CandidateCard({ candidate, choose, disabled, simple = false }: { candidate: Candidate; choose?: (id: string) => void; disabled?: boolean; simple?: boolean }) {
  const [open, setOpen] = useState(false);
  const { dspm_prediction: prediction, preliminary_baseline: baseline, metadata, compatibility } = candidate;
  const values = prediction ? metricValues(prediction.aggregated_contributions).sort((a, b) => Math.abs(b[1])-Math.abs(a[1])).slice(0, 8) : [];
  return <article className="surface candidate">
    <div className="row-between"><strong>{metadata.name}</strong><span className="tag">{metadata.provider ?? "Catalog"}</span></div>
    <p className="muted">{pretty(metadata.row_count)} rows · {pretty(metadata.column_count)} columns · Target {metadata.target_column ?? "unknown"}</p>
    {prediction ? <p><strong>{prediction.displayed_suitability_score.toFixed(2)} / 100</strong> DSPM suitability
      {prediction.readiness === "experimental" && <span className="tag warning"> Experimental</span>}</p>
      : baseline?.score != null ? <p>Rule-based baseline · {baseline.score.toFixed(2)} / 100</p>
      : <p className="muted">Suitability score unavailable</p>}
    {(metadata.target_column == null || metadata.row_count == null || metadata.column_count == null) &&
      <p className="muted">The provider supplied limited information. Review the downloaded data before training.</p>}
    {compatibility?.status && <p>{label(compatibility.status)}</p>}
    {!!compatibility?.reasons?.length && <ul className="muted">{compatibility.reasons.map(reason => <li key={reason}>{reason}</li>)}</ul>}
    <p className="muted">License {metadata.license ?? "unreported"}{metadata.dataset_id ? ` · ID ${metadata.dataset_id}` : ""}</p>
    {(metadata.description || metadata.source_url) && <details><summary>Source and description</summary>
      {metadata.description && <p>{metadata.description}</p>}{metadata.source_url && <p className="break-all muted">{metadata.source_url}</p>}
    </details>}
    {candidate.feature_values && <details><summary>Feature values and provenance</summary>
      <pre>{JSON.stringify({ values: candidate.feature_values, provenance: candidate.feature_evidence }, null, 2)}</pre>
    </details>}
    {open && prediction && <details><summary>Recorded prediction and SHAP values</summary>
      <pre>{JSON.stringify(prediction, null, 2)}</pre>
    </details>}
    {values.length > 0 && <button className="button compact" aria-expanded={open} onClick={() => setOpen(!open)}>
      {open ? "Hide explanation" : simple ? "Why this dataset?" : "Explain suitability"}
    </button>}
    {open && <Suspense fallback={<p>Loading chart…</p>}><Chart title="Recorded SHAP contributions" names={values.map(v => label(v[0]))} values={values.map(v => v[1])} /></Suspense>}
    {choose && <button className="button compact" disabled={disabled} onClick={() => choose(candidate.id)}>Select dataset</button>}
  </article>;
}

export function Question({ pending, dataset, busy, submit, candidate, guided = false, prediction, prompt = "" }: {
  pending: Pending; dataset?: DatasetRecord; busy: boolean; submit: (decision: Evidence) => void; candidate: string; guided?: boolean; prediction?: string | null; prompt?: string;
}) {
  const [task, setTask] = useState(() => {
    if (!guided) return "";
    if (/\b(cluster|clustering|segment|segmentation)\b/i.test(prompt)) return "clustering";
    if (/\b(regression|price|cost|revenue)\b/i.test(prompt)) return "regression";
    if (/\b(binary|churn|whether|yes or no)\b/i.test(prompt)) return "binary_classification";
    if (/\b(multiclass|multi-class|species)\b/i.test(prompt)) return "multiclass_classification";
    return "";
  });
  const [target, setTarget] = useState("");
  const [selected, setSelected] = useState("");
  const [terms, setTerms] = useState(false);
  const [dedupe, setDedupe] = useState(true);
  useEffect(() => { if (candidate) setSelected(candidate); }, [candidate]);
  const choices = pending.options.filter(option => typeof option.candidate_id === "string");
  const targets = pending.options.filter(option => typeof option.target === "string");
  const member = pending.options.filter(option => typeof option.member === "string");
  const [selectedMember, setMember] = useState("");
  return <section className="surface question" aria-label="Pending question">
    <span className="tag warning">Your input is needed</span>
    <h3>{guided && pending.kind === "preprocessing" ? "Ready to train?" : pending.question}</h3>
    {pending.kind === "requirements" && <>
      <label>Problem type<select value={task} onChange={event => setTask(event.target.value)}>
        <option value="">Choose a task</option>{TASKS.map(item => <option key={item} value={item}>{label(item)}</option>)}</select></label>
      {!guided && task !== "clustering" && <label>Target column, if known<input value={target} onChange={event => setTarget(event.target.value)} /></label>}
      <button className="button primary" disabled={busy || !task} onClick={() => submit({ approved: true, problem_type: task,
        ...(task !== "clustering" && target.trim() ? { target: target.trim() } : {}), ...(dataset ? { dataset_id: dataset.id } : {}) })}>Confirm requirements</button>
    </>}
    {["dataset", "acquisition"].includes(pending.kind) && <>
      {!!targets.length && <label>Target column<select value={target} onChange={event => setTarget(event.target.value)}>
        <option value="">Choose a column</option>{targets.map(option => <option key={String(option.target)}>{String(option.target)}</option>)}
      </select></label>}
      {!!choices.length && <label>Recommended dataset<select value={selected} onChange={event => setSelected(event.target.value)}>
        <option value="">Choose a dataset</option>{choices.map((option, index) => <option key={index} value={String(option.candidate_id)}>{String(option.name ?? option.candidate_id)}</option>)}
      </select></label>}
      {!!member.length && <label>Archive member<select value={selectedMember} onChange={event => setMember(event.target.value)}>
        <option value="">Choose a file</option>{member.map(option => <option key={String(option.member)}>{String(option.member)}</option>)}</select></label>}
      {!!choices.length && <label className="check"><input type="checkbox" checked={terms} onChange={event => setTerms(event.target.checked)} /> I reviewed the dataset terms and license</label>}
      <div className="actions">
        {!!choices.length && <button className="button primary" disabled={busy || !selected || !terms || (!!member.length && !selectedMember)}
          onClick={() => submit({ approved: true, candidate_id: selected, ...(selectedMember ? { member: selectedMember } : {}) })}>Use selected candidate</button>}
        {(dataset || targets.length > 0) && <button className="button" disabled={busy || (!!targets.length && !target)}
          onClick={() => submit({ approved: true, dataset_id: dataset?.id ?? targets[0]?.dataset_id, ...(target ? { target } : {}) })}>Use CSV</button>}
        {!choices.length && <button className="button" disabled={busy} onClick={() => submit({ approved: true, search: true })}>{guided ? "Find a dataset" : "Search providers"}</button>}
        {!choices.length && <button className="button" disabled={busy}
          onClick={() => submit({ approved: true, synthetic: true })}>Approve synthetic demo data</button>}
      </div>
    </>}
    {pending.options.flatMap(option => Array.isArray(option.issues) ? option.issues.map(String) : []).map(issue => <p role="alert" key={issue}>{issue}</p>)}
    {pending.kind === "preprocessing" && <>
      {guided && prediction && <div>
        <p>Predicting <strong>{prediction}</strong></p>
        {!!targets.length && <details><summary>Change column</summary><select aria-label="Column to predict" value={target || prediction} onChange={event => setTarget(event.target.value)}>
          {targets.map(option => <option key={String(option.target)}>{String(option.target)}</option>)}
        </select></details>}
      </div>}
      <details open={!guided}><summary>Preprocessing options</summary><label className="check"><input type="checkbox" checked={dedupe} onChange={event => setDedupe(event.target.checked)} /> Remove exact duplicates before fitting</label></details>
      <button className="button primary" disabled={busy} onClick={() => submit({ approved: true, preprocessing: { drop_duplicates: dedupe }, ...(target ? { target } : {}) })}>{guided ? "Train model" : "Confirm preprocessing"}</button>
    </>}
    {pending.kind === "training" && <button className="button primary" disabled={busy} onClick={() => submit({ approved: true })}>Start local CPU training</button>}
    {pending.kind === "resources" && <button className="button" disabled={busy} onClick={() => submit({ approved: true })}>Check resources again</button>}
    <button className="button compact" disabled={busy} onClick={() => submit({ approved: false })}>Decline and stop</button>
  </section>;
}

function plotSeries(value: unknown, mode: "lines" | "markers") {
  const records = Array.isArray(value) ? value : value ? [value] : [];
  return records.flatMap((record: { name?: string; x?: unknown; y?: unknown }) => {
    if (!Array.isArray(record.x) || !Array.isArray(record.y) || !record.x.length || record.x.length !== record.y.length ||
      !record.x.every(Number.isFinite) || !record.y.every(Number.isFinite)) return [];
    return [{ name: record.name, x: record.x as number[], y: record.y as number[], mode }];
  });
}

export function Activity({ snapshot, dataset, busy, submit, faculty = false, guided = false }: {
  snapshot?: Snapshot; dataset?: DatasetRecord; busy: boolean; submit: (data: Evidence) => void; faculty?: boolean; guided?: boolean;
}) {
  const [candidate, setCandidate] = useState("");
  const [chart, setChart] = useState("");
  const state = snapshot?.state;
  const requirements = state?.data.requirements;
  const resources = state?.data.resources;
  const models = state?.data.models;
  const candidates = snapshot?.dspm?.candidates ?? state?.data.dataset_candidates ?? [];
  const metrics = metricValues(snapshot?.training?.["evaluation_report.json"]?.metrics);
  const visuals = snapshot?.training?.["visualizations.json"];
  const plots = [
    ["ROC curves", plotSeries(visuals?.roc, "lines")],
    ["Actual versus predicted", plotSeries(visuals?.actual_vs_predicted, "markers")],
    ["Cluster projection", plotSeries(visuals?.projection, "markers")],
  ] as const;
  const firstPlot = plots.find(([, series]) => series.length > 0);
  const rawMatrix = visuals?.confusion_matrix as { x?: string[]; y?: string[]; z?: number[][] } | undefined;
  const comparisons = snapshot?.training?.["model_comparison.json"];
  const activeEvents = snapshot?.timeline ?? [];
  const latest = activeEvents.filter(event => event.event_type.startsWith("workflow.agent.")).at(-1);
  const feed = activeEvents.filter(event => !event.event_type.includes("state.changed")).slice(-18).reverse();
  const scores = candidates.flatMap(item => item.dspm_prediction ? [[item.metadata.name, item.dspm_prediction.displayed_suitability_score] as const] : []);
  if (guided) return <div className="stack">
    {state?.pending && <Question guided={state.input.guided} prompt={state.input.prompt} prediction={state.data.dataset?.target} key={state.pending.id} pending={state.pending} dataset={dataset} busy={busy} submit={submit} candidate={candidate} />}
    {snapshot?.overview.status === "running" && !state?.pending && <section className="surface">
      <h3>Progress</h3><p role="status">{snapshot.training_job?.status === "running" ? "Training your model…" : state?.data.dataset ? "Preparing your model…" : "Checking your project and data…"}</p>
      <progress aria-label="Workflow in progress" />
    </section>}
    {state?.pending?.kind === "acquisition" && candidates.length > 0 && <section className="surface stack">
      <h3>Dataset recommendations</h3>
      {candidates.map(item => <CandidateCard key={item.id} candidate={item} simple choose={setCandidate} disabled={busy} />)}
    </section>}
    {snapshot?.overview.status === "completed" && <>
      <section className="surface">
        <h3>{label(state?.data.selected_model?.algorithm ?? "Evaluation")}</h3>
        <dl className="metrics-grid">{metrics.slice(0, 4).map(([key, value]) => <div key={key}><dt>{label(key)}</dt><dd>{value.toFixed(4)}</dd></div>)}</dl>
        {firstPlot && <Suspense fallback={<p>Loading evaluation chart…</p>}>
          <Chart title={firstPlot[0]} series={firstPlot[1]} />
        </Suspense>}
      </section>
      <ProjectExport run={snapshot.overview.run_id} />
    </>}
    {snapshot && <details className="surface"><summary>Technical details</summary>
      <Activity snapshot={snapshot} busy={busy} submit={submit} faculty />
    </details>}
  </div>;
  return <div className="activity stack">
    <ol className="stepper" aria-label="Agent workflow">
      {AGENTS.map(([id, name], index) => {
        const status = latest?.agent_id === id && latest.event_type.endsWith(".started") ? "running" : state?.agents[id]?.status ?? "pending";
        return <li key={id} data-status={status} title={label(status)}>
          <span className="step-dot">{status === "completed" ? <Check size={13} /> : index + 1}</span>
          <span>{name}<small>{label(status)}</small></span>
        </li>;
      })}
    </ol>
    {!snapshot ? <div className="empty-state"><ActivityIcon size={28} /><h3>No active workflow</h3>
      <p>Describe a project to see agent decisions, dataset recommendations, and actual results here.</p></div> : <>
      {latest && <section className="surface active-agent"><GitBranch size={18} /><div><strong>{latest.message}</strong>
        <p className="muted">{label(latest.agent_id)} · {label(snapshot.overview.status)}</p></div></section>}
      {!faculty && state?.pending && <Question guided={state.input.guided} prompt={state.input.prompt} prediction={state.data.dataset?.target} key={state.pending.id} pending={state.pending} dataset={dataset} busy={busy} submit={submit} candidate={candidate} />}
      {requirements && <section className="surface"><h3><ListChecks size={16} /> Requirements</h3>
        <p>{requirements.project_title}</p><p className="muted">{requirements.problem_type && label(requirements.problem_type)} · Target {requirements.target_column ?? "pending or not applicable"}</p>
        {requirements.problem_statement && <p>{requirements.problem_statement}</p>}
        {requirements.domain && <p>Domain {requirements.domain}</p>}
        {!!requirements.expected_features?.length && <p>Expected features {requirements.expected_features.join(", ")}</p>}
        {!!requirements.assumptions?.length && <details><summary>Recorded assumptions</summary><ul>{requirements.assumptions.map(item => <li key={item}>{item}</li>)}</ul></details>}
      </section>}
      {resources && <section className="surface"><h3><Cpu size={16} /> Local resources</h3><dl className="metrics-grid">
        <div><dt>CPU cores</dt><dd>{resources.logical_cores}</dd></div><div><dt>Available RAM</dt><dd>{(resources.available_ram_bytes / 2**30).toFixed(1)} GiB</dd></div><div><dt>Total RAM</dt><dd>{(resources.total_ram_bytes / 2**30).toFixed(1)} GiB</dd></div>
        <div><dt>Free disk</dt><dd>{(resources.available_storage_bytes / 2**30).toFixed(1)} GiB</dd></div><div><dt>Worker threads</dt><dd>{resources.threads}</dd></div>
      </dl></section>}
      {!!snapshot.dspm?.providers?.length && <section className="surface"><h3>Dataset search</h3><p>{snapshot.dspm.providers.map(item => `${item.provider} · ${item.status}`).join(" / ")}</p></section>}
      {!!candidates.length && <section className="stack"><div className="row-between"><h3>Dataset recommendations</h3>
        {scores.length > 1 && <button className="button compact" onClick={() => setChart(chart === "scores" ? "" : "scores")}>Compare scores</button>}</div>
        {chart === "scores" && <Suspense fallback={<p>Loading chart…</p>}><Chart title="Recorded DSPM suitability" names={scores.map(item => item[0])} values={scores.map(item => item[1])} /></Suspense>}
        {candidates.map(item => <CandidateCard key={item.id} candidate={item} choose={!faculty && state?.pending?.kind === "acquisition" ? setCandidate : undefined} disabled={busy} />)}
      </section>}
      {state?.data.profile && <section className="surface"><h3>Data engineering</h3>
        <p>{String(state.data.profile.rows ?? "Unknown")} rows · {String(state.data.profile.column_count ?? "Unknown")} columns</p>
        {snapshot.training?.["preprocessing_report.json"] && <details><summary>Fitted preprocessing report</summary>
          <pre>{JSON.stringify(snapshot.training["preprocessing_report.json"], null, 2)}</pre></details>}
      </section>}
      {!!models?.length && <section className="surface"><h3><FlaskConical size={16} /> Model recommendations</h3>
        <p className="muted">{state?.input.optimize ? "Optimization enabled" : "Fast mode"} · All training runs locally</p>
        <ul className="model-list">{models.map(model => <li key={model.name}><strong>{label(model.name)}</strong><p>{model.reason}</p>
          {model.estimated_cost && <small>Estimated cost {model.estimated_cost}</small>}</li>)}</ul>
        {comparisons && <details><summary>Recorded model comparisons</summary><pre>{JSON.stringify(comparisons, null, 2)}</pre></details>}
      </section>}
      {snapshot.training_job && <section className="surface"><h3>Local training</h3>
        <p role="status">Worker {label(snapshot.training_job.status)}</p>
        {snapshot.training_job.status === "running" && <progress aria-label="Local CPU training in progress" />}
        {snapshot.training_job.error && <p role="alert">{snapshot.training_job.error}</p>}
      </section>}
      {!!metrics.length && <section className="surface"><h3>Evaluation{state?.data.selected_model ? ` · ${label(state.data.selected_model.algorithm)}` : ""}</h3>
        <p className="muted">Split {String(snapshot.training?.["evaluation_report.json"]?.split ?? "unknown")}</p>
        <dl className="metrics-grid">{metrics.slice(0, 12).map(([key, value]) => <div key={key}><dt>{label(key)}</dt><dd>{value.toFixed(4)}</dd></div>)}</dl>
        <button className="button compact" onClick={() => setChart(chart === "evaluation" ? "" : "evaluation")}>Evaluation chart</button>
        {chart === "evaluation" && <Suspense fallback={<p>Loading chart…</p>}><Chart title="Recorded evaluation metrics (original units)" names={metrics.map(item => label(item[0]))} values={metrics.map(item => item[1])} /></Suspense>}
        {plots.filter(([, series]) => series.length).map(([title, series]) => <div key={title}>
          <button className="button compact" onClick={() => setChart(chart === title ? "" : title)}>{title}</button>
          {chart === title && <Suspense fallback={<p>Loading chart…</p>}><Chart title={title} series={series} /></Suspense>}
        </div>)}
        {rawMatrix?.x && rawMatrix.y && rawMatrix.z && <details><summary>Confusion matrix</summary>
          <div className="overflow-auto"><table><caption>Actual classes by row and predicted classes by column</caption>
            <thead><tr><th scope="col">Class</th>{rawMatrix.x.map(name => <th scope="col" key={name}>{name}</th>)}</tr></thead>
            <tbody>{rawMatrix.z.map((row, index) => <tr key={index}><th scope="row">{rawMatrix.y?.[index]}</th>
              {row.map((count, cell) => <td key={cell} data-count={count}>{count}</td>)}</tr>)}</tbody>
          </table></div>
        </details>}
        <details><summary>Full evaluation evidence</summary><pre>{JSON.stringify(snapshot.training?.["evaluation_report.json"], null, 2)}</pre></details>
      </section>}
      {state?.data.development && <section className="surface"><h3>Development artifacts</h3>
        <p>Static validation · {state.data.development.validation?.validation_status ?? "unavailable"}</p>
        <ul>{state.data.development.files.map(file => <li key={file}><code>{file}</code></li>)}</ul>
      </section>}
      {!faculty && snapshot.overview.status === "completed" && <ProjectExport key={snapshot.overview.run_id} run={snapshot.overview.run_id} />}
      <details className="surface"><summary>What happened</summary>
        {!feed.length && <p className="muted">Waiting for recorded events.</p>}
        <ol className="feed">{feed.map(event => <li key={event.event_id}>
          <time dateTime={event.timestamp}>{new Date(event.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}</time>
          <div><strong>{event.event_type.endsWith(".started") ? "Started" : event.event_type.endsWith(".finished") ? "Finished" : "Updated"} {label(event.agent_id)}</strong></div>
        </li>)}</ol>
      </details>
    </>}
  </div>;
}
