/** Turn run-specific ADAML artifacts into the six Developer Console summaries and calculations. */
import { lazy, Suspense, useState } from "react";
import { Fields, readable, Table, type Inspection } from "./InspectionSummary";

const Chart = lazy(() => import("./RecordedChart"));
export const stages = [
  ["requirements", "Requirement Analysis"], ["resource_analysis", "Resource Analysis"], ["dataset", "Dataset"],
  ["data_engineering", "Data Engineering"], ["model_selection", "Model Selection"], ["training", "Training"],
  ["evaluation", "Evaluation"], ["development", "Development"],
] as const;

type RecordData = Record<string, unknown>;
export type SelectedDataset = { dataset?: { metadata?: { name?: string; provider?: string; dataset_id?: string } } };
export type ExportEvidence = { export_id: string; standalone_verification?: RecordData; algorithm?: string; status?: string };
type Score = { components: Record<string, number | null>; weights: Record<string, number>; contributions: Record<string, number>; score: number; baseline?: number; fold_std?: number; interpretability_policy?: string };
type Pipeline = { model: string; rank?: number; score?: number; status: string; failure?: string; preprocessing?: RecordData; validation?: RecordData; parameters?: RecordData; suitability?: Score; checks?: Check[]; trials?: { status: string }[]; duration_seconds?: number; resource_measurements?: RecordData; selection_reason?: string };
type Check = { id: string; name?: string; status: string; severity?: string; observed?: unknown; actual?: unknown; expected?: unknown; agent?: string; corrective_action?: string; description?: string };
type Feature = { name: string; formula: string; inputs?: RecordData; value?: number | null; availability?: string };

export function value(input: unknown): string {
  if (input == null) return "Unavailable";
  if (typeof input === "number") return Number.isFinite(input) ? new Intl.NumberFormat(undefined, { maximumFractionDigits: 6 }).format(input) : "Unavailable";
  if (typeof input === "boolean") return input ? "Yes" : "No";
  if (Array.isArray(input)) return input.length ? input.map(value).join(", ") : "None";
  if (typeof input === "object") return Object.entries(input).map(([key, item]) => readable(key) + " " + value(item)).join("; ") || "None";
  return String(input);
}

export const checkTable = (checks: Check[]) => <Table columns={["Check", "Result", "Observed", "Expected", "Responsible agent", "Action"]}
  rows={checks.map(check => [check.name ?? readable(check.id), [readable(check.status), check.severity === "blocking" ? "Required" : ""].filter(Boolean).join(" · "),
    value(check.actual ?? check.observed), value(check.expected), readable(check.agent), check.corrective_action ?? check.description ?? "Unavailable"])} />;

export function WorkflowSummary({ data, technical = false }: { data: Inspection; technical?: boolean }) {
  const [selection, select] = useState("");
  const name = selection || stages.find(([id]) => data.state?.agents?.[id]?.status === "running")?.[0] || stages[0][0];
  const attempts = data.agents?.[name] ?? [];
  const routes = (data.decisions ?? []).filter(event => event.event_type === "workflow.route");
  return technical ? <>
    <label>Agent <select value={name} onChange={event => select(event.target.value)}>{stages.map(([id, label]) => <option key={id} value={id}>{label}</option>)}</select></label>
    <Table columns={["Attempt", "Input fields", "Processing", "Tools", "Output fields", "Status"]} rows={attempts.map(({ evidence }, i) => [
      i + 1, Object.keys((evidence["input.json"]?.inputs ?? {}) as object).map(readable).join(", ") || "Unavailable",
      value(evidence["execution_statistics.json"]?.activity), value(evidence["tool_calls.json"]?.credited_services),
      Object.keys((evidence["output.json"]?.updates ?? {}) as object).map(readable).join(", ") || "Unavailable",
      readable(evidence["execution_statistics.json"]?.status),
    ])} />
    <h3>Recorded route</h3>
    <ol className="flex flex-wrap gap-2">{routes.map((event, index) => <li key={index} className="rounded border border-slate-700 px-2 py-1">
      {readable(event.agent_id)} → {readable(event.payload?.next)}
    </li>)}</ol>
  </> : <>
    <p>{data.overview?.prompt ?? data.state?.input?.prompt ?? "No prompt was recorded."}</p>
    <Table columns={["Agent", "Responsibility", "Input", "Output", "Status", "Time", "Recorded next step"]} rows={stages.map(([id, label]) => {
      const agent = data.state?.agents?.[id];
      const record = data.agents?.[id]?.at(-1)?.evidence;
      const fields = (item: unknown) => Object.keys((item ?? {}) as object).map(readable).join(", ") || "Unavailable";
      return [label, agent?.activity ?? "Awaiting execution evidence", fields(record?.["input.json"]?.inputs),
        fields(record?.["output.json"]?.updates), readable(agent?.status ?? "pending"),
        agent?.seconds == null ? "Unavailable" : value(agent.seconds) + " s",
        readable(routes.filter(event => event.agent_id === id).at(-1)?.payload?.next)];
    })} />
  </>;
}

export function DatasetSummary({ data, metadata, technical = false }: { data: Inspection; metadata?: SelectedDataset; technical?: boolean }) {
  const candidates = data.dspm?.candidates ?? [];
  const search = data.dspm as { queries?: string[]; providers?: { provider: string; status: string; message?: string; count?: number;
    requests?: { query?: string; http_status?: number; seconds?: number; error?: string; count?: number; compatible_count?: number }[] }[];
    retrieval?: { retrieved?: number; duplicates?: number; rejected?: { id: string; provider: string; reasons: string[] }[]; shortlisted?: number; seconds?: number } } | undefined;
  const [selection, select] = useState("");
  const stored = metadata?.dataset?.metadata;
  const chosen = data.state?.interactions?.filter(item => item.response?.candidate_id).at(-1)?.response?.candidate_id;
  const sourceMatch = stored?.dataset_id && candidates.find(item => item.metadata.dataset_id === stored.dataset_id && item.metadata.provider === stored.provider);
  const selected = sourceMatch || candidates.find(item => item.id === chosen);
  const item = candidates.find(item => item.id === selection) ?? selected ?? candidates[0];
  const prediction = item?.dspm_prediction as (NonNullable<typeof item.dspm_prediction> & {
    base_prediction?: number; model_name?: string; clipping_adjustment?: number;
    feature_contributions?: { feature: string; original_feature: string; transformed_value: number }[];
    tolerance?: { absolute: number; relative: number };
  }) | undefined;
  const scored = candidates.flatMap(candidate => {
    const score = candidate.ranking_score ?? candidate.dspm_prediction?.displayed_suitability_score ?? candidate.preliminary_baseline?.score;
    return typeof score === "number" ? [{ candidate, score }] : [];
  });
  const highest = [...scored].sort((a, b) => b.score - a.score)[0]?.candidate;
  const totals = Object.entries(prediction?.aggregated_contributions ?? {});
  const sum = totals.reduce((total, [, points]) => total + points, 0);
  const base = prediction?.base_prediction ?? prediction?.base_value;
  const raw = prediction?.raw_prediction;
  const reconstructed = base != null && totals.length ? base + sum : undefined;
  const error = raw != null && reconstructed != null ? Math.abs(raw - reconstructed) : undefined;
  const verified = error != null && raw != null && prediction?.tolerance
    ? error <= prediction.tolerance.absolute + prediction.tolerance.relative * Math.abs(raw) : undefined;
  if (!technical) {
    const dataset = data.state?.data.dataset;
    const synthetic = data.state?.interactions?.some(item => item.response?.synthetic);
    const upload = data.state?.interactions?.some(item => item.response?.dataset_id);
    return <><Fields entries={[
      ["Original requirement", value(data.overview?.prompt)], ["Problem", readable(data.state?.data.requirements?.problem_type)], ["Target", dataset?.target ?? "Unavailable"],
      ["Selection", selected?.metadata.name ?? stored?.name ?? dataset?.path?.split("/").at(-1) ?? "Awaiting dataset"],
      ["Source", selected?.metadata.provider ?? stored?.provider ?? (synthetic ? "Synthetic data" : upload ? "User-provided CSV" : "Source not recorded")],
      ["Method", selected ? "User selected a recommendation" : synthetic ? "Approved synthetic data" : upload || stored?.provider === "local" || stored?.provider === "upload" ? "Provided dataset" : stored?.provider === "synthetic" ? "Synthetic dataset" : "No selection method recorded"],
      ["Recorded candidates", candidates.length || "No shortlist recorded"],
      ["Provider results", value(search?.retrieval?.retrieved)], ["Duplicates removed", value(search?.retrieval?.duplicates)],
      ["Rejected", value(search?.retrieval?.rejected?.length)], ["Passed to ranking", value(search?.retrieval?.shortlisted)],
      ["Compatible candidates", candidates.some(candidate => candidate.compatibility?.status) ? candidates.filter(candidate => candidate.compatibility?.status === "compatible").length : "Unavailable"],
      ["Highest-ranked", highest?.metadata.name ?? "Unavailable"],
      ["Selected suitability", selected ? value(scored.find(entry => entry.candidate.id === selected.id)?.score) : "Unavailable"],
    ]} />
    {!!search?.providers?.length && <Table columns={["Provider", "Results", "Status"]} rows={search.providers.map(provider =>
      [readable(provider.provider), value(provider.count), provider.message ?? readable(provider.status)])} />}
    <Table columns={["Dataset", "Source", "Rows", "Columns", "Suitability", "Status"]} rows={candidates.map(candidate => [
      <strong>{candidate.metadata.name}{candidate.id === selected?.id && " · Selected"}{candidate.id === highest?.id && " · Highest ranked"}</strong>,
      value(candidate.metadata.provider), value(candidate.metadata.row_count), value(candidate.metadata.column_count),
      value(scored.find(entry => entry.candidate.id === candidate.id)?.score), readable(candidate.compatibility?.status),
    ])} />
    {selected && prediction && <p>{prediction.readiness === "experimental" ? "Experimental DSPM score." : "Recorded DSPM score."}
      {" "}The largest recorded influences were {totals.length ? [...totals].sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 2)
        .map(([name, points]) => readable(name).toLowerCase() + " (" + (points > 0 ? "+" : "") + value(points) + " points)").join(" and ") : "unavailable"}.</p>}
    </>;
  }
  const searchDetails = search?.queries?.length ? <>
    <p>Search queries � {search.queries.join(" � ")}</p>
    <Table columns={["Provider", "Query", "Results", "Passed filters", "Status", "Seconds"]} rows={(search.providers ?? []).flatMap(provider =>
      (provider.requests ?? []).map(record => [readable(provider.provider), value(record.query), value(record.count), value(record.compatible_count),
        record.error ? readable(record.error) : value(record.http_status), value(record.seconds)]))} />
    {!!search.retrieval?.rejected?.length && <details><summary>Why candidates were filtered out</summary>
      <Table columns={["Dataset ID", "Provider", "Reason"]} rows={search.retrieval.rejected.map(row => [row.id, readable(row.provider), row.reasons.join(" ")])} />
    </details>}
  </> : null;
  if (!item) return <>{searchDetails}<p>No DSPM calculation was recorded for this workflow.</p></>;
  const features = Array.isArray(item.feature_evidence) ? item.feature_evidence as Feature[] : [];
  return <>
    {searchDetails}
    <label>Dataset <select value={item.id} onChange={event => select(event.target.value)}>{candidates.map(candidate => <option key={candidate.id} value={candidate.id}>{candidate.metadata.name}</option>)}</select></label>
    <Fields entries={[["Scoring method", prediction ? "Trained DSPM" : item.preliminary_baseline ? "Rule-based fallback" : "Unavailable"],
      ["Score", value(prediction?.displayed_suitability_score ?? item.preliminary_baseline?.score)], ["Model", value(prediction?.model_name)],
      ["Version", value(prediction?.model_version)], ["Readiness", readable(prediction?.readiness)], ["Recorded input features", features.length || "Unavailable"]]} />
    {!prediction && item.preliminary_baseline && <p>The rule baseline adds weighted normalized values and divides by the sum of available weights. Semantic similarity is mapped with (cosine + 1) � 2.</p>}
    {prediction?.readiness === "experimental" && <p>This experimental DSPM was trained against rule-generated scores. Its score estimates dataset fit on a 0–100 scale.</p>}
    {scored.length > 0 && <Suspense fallback={<p>Loading chart…</p>}><Chart title="Dataset suitability" names={scored.map(({ candidate }) => candidate.metadata.name + (candidate.metadata.dataset_id ? " · " + candidate.metadata.dataset_id : ""))} values={scored.map(entry => entry.score)} /></Suspense>}
    <Table columns={["Feature", "Actual input", "Calculation", "Value", "Availability", "Model input"]} rows={features.map(feature => [
      readable(feature.name), <details><summary>Recorded inputs</summary><pre className="whitespace-pre-wrap">{JSON.stringify(feature.inputs, null, 2)}</pre></details>,
      feature.formula, value(feature.value), readable(feature.availability),
      value(prediction?.feature_contributions?.find(part => part.feature === feature.name)?.transformed_value),
    ])} />
    {totals.length > 0 && <><h3>SHAP contributions</h3>
      <p>Raw prediction = base value + sum of signed contributions.</p>
      <Fields entries={[["Base prediction", value(base)], ["Sum", value(sum)], ["Reconstructed", value(reconstructed)], ["Recorded raw", value(raw)],
        ["Clipping adjustment", value(prediction?.clipping_adjustment)], ["Difference", error?.toExponential(3) ?? "Unavailable"],
        ["Verified within recorded tolerance", value(verified)]]} />
      <Table columns={["Factor", "Contribution", "Effect"]} rows={totals.map(([factor, points]) => [
        readable(factor), value(points), points > 0 ? "Raises suitability" : points < 0 ? "Lowers suitability" : "No change",
      ])} />
      {base != null && reconstructed != null && <Suspense fallback={<p>Loading chart…</p>}><Chart title="SHAP waterfall" waterfall={{ base, factors: totals.map(([name, points]) => ({ name: readable(name), points })) }} /></Suspense>}
    </>}
  </>;
}

export function ProcessingSummary({ data, technical = false }: { data: Inspection; technical?: boolean }) {
  const profile = data.training?.["dataset_profile.json"] ?? data.state?.data.profile;
  const split = data.training?.["pipeline_split.json"];
  const processing = data.training?.["preprocessing_report.json"];
  const features = data.training?.["feature_report.json"];
  const options = (processing?.options ?? {}) as RecordData;
  const checks = (data.training?.["pipeline_validation.json"]?.checks ?? []) as Check[];
  return technical ? <>
    <p>Imputers, encoders and scalers are fitted inside each training fold. Saved feature dimensions describe the fitted pipeline.</p>
    <Table columns={["Operation", "Before", "After or configuration", "Status"]} rows={[
      ["Separate target", value(data.state?.data.dataset?.target), "Excluded from inputs when the named check passed", readable(checks.find(check => check.id === "target_exclusion")?.status)],
      ["Handle duplicates", value(profile?.duplicates), value(processing?.duplicates_removed), processing?.duplicates_removed != null ? "Recorded removals" : "Unavailable"],
      ["Split by effective input groups", value(profile?.rows), value(split?.development_rows) + " development · " + value(split?.test_rows) + " holdout", split ? "Recorded" : "Unavailable"],
      ["Handle missing values", value(profile?.missing), value(options.numeric_imputation) + " · " + value(options.categorical_imputation), processing ? "Fitted pipeline settings" : "Unavailable"],
      ["Encode categories", value(options.ordinal_categories), processing ? "Ordinal mapping where configured; one-hot for remaining categories" : "Unavailable", processing ? "Fitted pipeline method" : "Unavailable"],
      ["Scale numerical inputs", value(options.scaling), value(processing?.effective_numeric_scaling), processing?.effective_numeric_scaling === "none" ? "Skipped" : processing?.effective_numeric_scaling ? "Recorded" : "Unavailable"],
      ["Handle outliers", value(options.clip_outliers), value(processing?.training_outliers_removed), options.remove_outliers || options.clip_outliers ? "Configured" : processing ? "Skipped" : "Unavailable"],
      ["Generate / select features", value(options.date_columns), value(features?.final_feature_count), features ? "Recorded fitted dimensions" : "Unavailable"],
    ]} />
    <h3>Leakage checks</h3>
    {checkTable(checks.filter(check => ["target_exclusion", "partition_overlap", "finite_development_transforms"].includes(check.id)))}
    <p>These checks cover structural leakage and exact overlapping input groups. Semantic leakage requires domain review.</p>
  </> : <Fields entries={[
    ["Original rows", value(profile?.rows)], ["Original columns", value(profile?.column_count)], ["Target", value(data.state?.data.dataset?.target)],
    ["Numeric columns in profile", value(Object.keys((profile?.numerical ?? {}) as object).length || undefined)],
    ["Categorical columns in profile", value(profile?.categorical == null ? undefined : Object.keys(profile.categorical as object).length)],
    ["Missing values", value(profile?.missing == null ? undefined : Object.values(profile.missing as Record<string, number>).reduce((a, b) => a + b, 0))],
    ["Duplicate rows", value(profile?.duplicates)], ["Class distribution", value(profile?.target_distribution)],
    ["Processed features", value(features?.final_feature_count)], ["Development rows", value(split?.development_rows)], ["Holdout rows", value(split?.test_rows)],
  ]} />;
}

export function scoreCheck(score: Score) {
  if (!score.components || !score.weights || !score.contributions || !Number.isFinite(score.score)
    || Object.entries(score.components).some(([key, item]) => item != null && (!Number.isFinite(item) || !Number.isFinite(score.weights[key])))) {
    return { applicable: undefined, reconstructed: undefined, error: undefined };
  }
  const terms = Object.entries(score.components).flatMap(([name, number]) =>
    typeof number === "number" && Number.isFinite(number) && Number.isFinite(score.weights[name]) ? [[number, score.weights[name]]] : []);
  const applicable = terms.reduce((total, [, weight]) => total + weight, 0);
  const reconstructed = applicable > 0 ? terms.reduce((total, [number, weight]) => total + 100 * number * weight, 0) / applicable : undefined;
  return { applicable, reconstructed, error: reconstructed == null ? undefined : Math.abs(reconstructed - score.score) };
}

export function PipelineSummary({ data, technical = false }: { data: Inspection; technical?: boolean }) {
  const comparison = data.training?.["model_comparison.json"];
  const pipelines = Array.isArray(comparison) ? comparison as Pipeline[] : [];
  const training = data.training?.["training_report.json"];
  const validation = data.training?.["pipeline_validation.json"];
  const policy = (data.training?.["pipeline_acceptance.json"] ?? validation?.policy ?? {}) as RecordData;
  const selected = pipelines.find(row => row.model === (validation?.selected_pipeline ?? data.state?.data.selected_model?.algorithm));
  const primary = String(training?.primary_metric ?? policy.primary_metric ?? "");
  const minimize = policy.direction === "minimize" || primary === "rmse";
  const best = [...pipelines].filter(row => typeof row.score === "number").sort((a, b) => (a.score! - b.score!) * (minimize ? 1 : -1))[0];
  const eligible = pipelines.filter(row => row.suitability && row.status === "validated");
  const tradeoffs = Object.entries(selected?.suitability?.contributions ?? {}).flatMap(([name, points]) => {
    const other = best?.suitability?.contributions[name];
    return other != null && points > other + 0.005 ? [readable(name) + " +" + (points - other).toFixed(2) + " points"] : [];
  });
  if (!technical) return <>
    <Fields entries={[["Selected pipeline", readable(selected?.model ?? data.state?.data.selected_model?.algorithm)],
      ["Best development metric", best ? readable(best.model) + " · " + value(best.score) : "Unavailable"],
      ["Primary metric", readable(primary)],
      ["Recorded candidates", Array.isArray(comparison) ? pipelines.length : "Unavailable"],
      ["Rejected candidates", Array.isArray(comparison) ? pipelines.filter(row => row.status !== "validated").length : "Unavailable"]]} />
    {(validation?.selection_reason ?? training?.selection_reason) != null && <p>{value(validation?.selection_reason ?? training?.selection_reason)}.</p>}
    {selected && best && selected !== best && tradeoffs.length > 0 && <p>{readable(selected.model)} ranked higher under the recorded policy. Its advantages over {readable(best.model).toLowerCase()} were {tradeoffs.join(", ")}.</p>}
    <Table columns={["Rank", "Algorithm", "Scaling setting", "Development score", "PSS", "Status"]} rows={[...pipelines].sort((a, b) => (a.rank ?? Infinity) - (b.rank ?? Infinity)).map(row => [
      value(row.rank), readable(row.model), readable(row.preprocessing?.scaling), value(row.score), value(row.suitability?.score), readable(row.status),
    ])} />
  </>;
  const metricRows = pipelines.filter(row => typeof row.score === "number");
  return <>
    <h3>Training and optimization</h3>
    <Fields entries={[["Seed", value(policy.seed)], ["Primary metric", readable(primary)], ["Trial method", data.state?.input.optimize ? "Seeded Optuna random search" : "Tuning not recorded as enabled"]]} />
    {metricRows.length > 0 && <Suspense fallback={<p>Loading chart…</p>}><Chart title={"Development " + readable(primary)} names={metricRows.map(row => readable(row.model))} values={metricRows.map(row => row.score!)} /></Suspense>}
    <h3>Pipeline validation</h3>
    {checkTable((validation?.checks ?? []) as Check[])}
    <h3>Pipeline Suitability Score</h3>
    <p>PSS = 100 × sum of weighted normalized values ÷ sum of applicable weights. The table uses this run’s recorded weights.</p>
    {eligible.length > 0 && <Suspense fallback={<p>Loading chart…</p>}><Chart title="Eligible pipeline suitability / 100" names={eligible.map(row => readable(row.model))} values={eligible.map(row => row.suitability!.score)} /><Chart title="Contributions to suitability" stacked={eligible.map(row => ({ name: readable(row.model), points: row.suitability!.contributions }))} /></Suspense>}
    {pipelines.map(row => {
      const score = row.suitability;
      const verification = score && scoreCheck(score);
      const gap = row.validation?.resampling_adjusted_rand;
      const formulas: Record<string, string> = {
        performance: primary === "rmse" ? "baseline ÷ (baseline + candidate RMSE), or 0.5 when both are zero" : primary === "silhouette" ? "(silhouette + 1) ÷ 2" : "Mean development macro F1",
        generalization: gap ? "max(0, mean adjusted Rand agreement)" : "1 ÷ (1 + fold standard deviation ÷ |mean score|); denominator uses 1 if the mean is zero",
        resources: "max(0, 1 − candidate wall time ÷ configured timeout)",
        execution: "1 for a candidate that passes development eligibility",
        interpretability: score?.interpretability_policy ?? "Algorithm-based interpretability policy",
      };
      const measurements: RecordData = { performance: { metric: row.score, baseline: score?.baseline },
        generalization: gap ?? { fold_scores: row.validation?.fold_scores, stdev: score?.fold_std, mean: row.score },
        resources: { candidate_seconds: row.duration_seconds, timeout_seconds: (policy.budget as RecordData | undefined)?.timeout_seconds },
        execution: row.status, interpretability: row.model };
      return <details key={row.model}><summary>{readable(row.model)} · {readable(row.status)}</summary>
        <Fields entries={[["Parameters", value(row.parameters)], ["Preprocessing", value(row.preprocessing)], ["Folds", value(row.validation?.folds)],
          ["Completed trials", value(row.trials?.filter(trial => trial.status === "COMPLETE").length)], ["Baseline", value(score?.baseline)],
          ["Development performance", value(row.score)], ["Runtime", value(row.duration_seconds)], ["Resource measurements", value(row.resource_measurements)],
          ["Decision", value(row.failure ?? row.selection_reason)]]} />
        {checkTable(row.checks ?? [])}
        {score && verification ? <>
          <Table columns={["Criterion", "Recorded inputs and formula", "Normalized", "Weight", "Points"]} rows={Object.entries(score.weights).map(([name, weight]) => [
            readable(name), <details><summary>{formulas[name] ?? "Recorded policy"}</summary><p>{value(measurements[name])}</p><p>100 × {value(score.components[name])} × {value(weight)} ÷ {value(verification.applicable)} = {value(score.contributions[name])}</p></details>,
            value(score.components[name]), value(weight * 100) + "%", value(score.contributions[name]),
          ])} />
          <Fields entries={[["Applicable weight", value(verification.applicable)], ["Recorded points sum", value(Object.values(score.contributions).reduce((a, b) => a + b, 0))],
            ["Reconstructed score", value(verification.reconstructed)], ["Recorded score", value(score.score)],
            ["Difference", verification.error?.toExponential(3) ?? "Unavailable"], ["Verification", verification.error == null ? "Calculation cannot be independently verified from the available execution records." : verification.error <= 1e-6 ? "Matches the recorded score" : "Does not match"]]} />
        </> : <p>Calculation cannot be independently verified from the available execution records.</p>}
      </details>;
    })}
  </>;
}

export function CorrectionSummary({ data, technical = false }: { data: Inspection; technical?: boolean }) {
  const history = data.state?.data.correction_history ?? [];
  if (!history.length) return <p>No cross-agent correction was recorded for this workflow.</p>;
  return <>{history.map(step => <section key={step.iteration} className="stack">
    <h3>{readable(step.issue.code)} · {readable(step.status)}</h3>
    <Fields entries={[["Detected by", readable(step.detected_by)], ["Responsible agent", readable(step.responsible_agent)], ["Issue", step.issue.error],
      ["Actual route", [step.detected_by, ...step.executions.map(item => item.agent)].map(readable).join(" → ")]]} />
    {technical && <>
      <p>{step.issue.candidate_failures}</p>
      <Fields entries={[["Original configuration", value((step as unknown as RecordData).before)],
        ["Invalidated artifacts", value((step as unknown as RecordData).invalidated_artifacts)],
        ["Planned stages", step.planned_stages.map(readable).join(" → ")]]} />
      <Table columns={["Reprocessed stage", "Outcome", "Recorded outputs"]} rows={step.executions.map(item => [
        readable(item.agent), readable(item.status), value((item as unknown as RecordData).outputs),
      ])} />
    </>}
  </section>)}</>;
}

export function FinalSummary({ data, exports, metadata, technical = false }: { data: Inspection; exports?: ExportEvidence[]; metadata?: SelectedDataset; technical?: boolean }) {
  const report = data.training?.["evaluation_report.json"];
  const metrics = Object.entries((report?.metrics ?? {}) as RecordData).filter(([, observed]) => typeof observed === "number");
  const assessment = data.training?.["pipeline_validation.json"];
  const charts = data.training?.["visualizations.json"] as {
    confusion_matrix?: { x: string[]; y: string[]; z: number[][] };
    actual_vs_predicted?: { x: number[]; y: number[] };
    cluster_distribution?: { x: number[]; y: number[] };
  } | undefined;
  const major = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "minority_recall", "roc_auc", "pr_auc_average_precision",
    "mse", "rmse", "mae", "r2", "silhouette", "davies_bouldin", "calinski_harabasz", "clusters", "noise_percentage"];
  const verified = exports?.filter(item => item.standalone_verification);
  const matrix = charts?.confusion_matrix;
  const scatter = charts?.actual_vs_predicted;
  const distribution = charts?.cluster_distribution;
  return <>
    <Fields entries={[["Original requirement", value(data.overview?.prompt)], ["Task", readable(data.state?.data.requirements?.problem_type)],
      ["Selected dataset", value(metadata?.dataset?.metadata?.name ?? data.state?.data.dataset?.path?.split("/").at(-1))],
      ["Selected model", readable(data.state?.data.selected_model?.algorithm)], ["Pipeline", readable(assessment?.selected_pipeline)],
      ["PSS", value((assessment?.suitability as Score | undefined)?.score)], ["Evaluation split", readable(report?.split)],
      ["Evaluation method", readable(report?.method)], ["Decision", readable(assessment?.decision)],
      ["Correction attempts", data.state?.data.correction_history?.length ?? "None recorded"],
      ["Standalone verification", exports == null ? "Unavailable" : verified?.length ? "Recorded for " + verified.length + " export(s)" : "No standalone verification recorded"],
      ...(technical ? metrics : metrics.filter(([name]) => major.includes(name))).map(([name, observed]): [string, string] => [readable(name), value(observed)])]} />
    {!technical && matrix && <><h3>Confusion matrix</h3><Table columns={["Actual class ↓ · Predicted →", ...matrix.x.map(String)]}
      rows={matrix.z.map((row, index) => [String(matrix.y[index]), ...row])} /></>}
    {!technical && (scatter || distribution) && <Suspense fallback={<p>Loading chart…</p>}>
      {scatter && <Chart title="Actual value (x) versus predicted value (y)" series={[{ ...scatter, mode: "markers" }]} />}
      {distribution && <Chart title="Rows per cluster" names={distribution.x.map(String)} values={distribution.y} />}
    </Suspense>}
    {technical && <><p>Candidate selection uses development evidence. The final evaluation measures the frozen pipeline separately.</p>
      <Fields entries={[["Development score", value(data.training?.["training_report.json"]?.validation_score)],
        ["Selection reason", value(assessment?.selection_reason)], ["Saved files", value(data.state?.data.development?.files)]]} />
      <Table columns={["Export", "Model", "Verification"]} rows={(exports ?? []).map(item => [
        item.export_id, readable(item.algorithm), value(item.standalone_verification),
      ])} />{checkTable((assessment?.checks ?? []) as Check[])}</>}
  </>;
}
