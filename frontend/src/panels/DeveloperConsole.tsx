/** Presents a separate read-only ADAML console with live trace refresh and recorded replay. */
import { useEffect, useState } from "react";
import { workflow } from "../services/workflows";
import { useWorkflow } from "../hooks/useWorkflow";

import { EventSummary, InspectionSummary, readable, type Inspection } from "./InspectionSummary";

import { WorkflowSummary, DatasetSummary, ProcessingSummary, PipelineSummary, CorrectionSummary, FinalSummary, type ExportEvidence, type SelectedDataset } from "./ConsoleSections";

const views = [
  ["workflow", "Agent Workflow"], ["dataset", "Dataset Evaluation"], ["processing", "Data Processing"],
  ["pipeline", "Pipeline Evaluation"], ["correction", "Self-Correction"], ["final", "Final Results"],
] as const;

type Run = { run_id: string; status: string; prompt?: string };
type Link = { source: string; target: string; count: number };
type View = (typeof views)[number][0];
type Snapshot = Inspection & { communication_graph?: Link[] };

function Communication({ links }: { links: Link[] }) {
  const names = [...new Set(links.flatMap(({ source, target }) => [source, target]))];
  const x = (name: string) => 82 + names.indexOf(name) * 125;
  if (!links.length) return <p>No observed handoffs are available yet.</p>;
  return <div className="overflow-auto" aria-label="Agent communication graph"><svg
    width={Math.max(500, names.length * 125 + 40)} height="190" role="img" aria-label="Observed agent handoffs">
    <defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
      <path d="M0,0 L7,3.5 L0,7 Z" fill="#93c5fd" />
    </marker></defs>
    {links.map((link, i) => <path key={i} d={`M ${x(link.source)} 130 Q ${(x(link.source)+x(link.target))/2} ${25+i%4*23} ${x(link.target)} 130`}
      fill="none" stroke="#93c5fd" strokeWidth={Math.min(5, 1+link.count)} markerEnd="url(#arrow)">
      <title>{link.source} to {link.target}: {link.count} fields</title></path>)}
    {names.map(name => <text key={name} x={x(name)} y="154" textAnchor="middle" fill="#e2e8f0" fontSize="11">
      {name.replaceAll("_", " ")}</text>)}
  </svg></div>;
}

function Disclosure({ title, children, initial = false }: { title: string; children: () => React.ReactNode; initial?: boolean }) {
  const [open, setOpen] = useState(initial);
  return <details open={initial || undefined} onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>{title}</summary>{open && children()}
  </details>;
}

export function DeveloperConsole({ close, initialRun = "", replay = false, shared }: { close: () => void; initialRun?: string; replay?: boolean; shared?: unknown }) {
  const [runs, setRuns] = useState<Run[]>([]);
  const [run, setRun] = useState(initialRun);
  const [view, setView] = useState<View>("workflow");
  const evidence = useWorkflow(run === initialRun && shared ? "" : run);
  const data = ((run === initialRun && shared ? shared : evidence.snapshot) ?? {}) as Snapshot;
  const [fault, setFault] = useState("");
  const [step, setStep] = useState(0);

  const [hasOlder, setHasOlder] = useState(false);
  async function refreshRuns(offset = 0) {
    try {
      setFault("");
      const found = await window.adaml?.inspectRuns(offset);
      setRuns(previous => offset ? [...new Map([...previous, ...(found ?? [])].map(item => [item.run_id, item])).values()] : found ?? []);
      setHasOlder(found?.length === 100);
      if (!run && found?.length) setRun(found[0].run_id);
    } catch {
      setFault("The local inspection API is unavailable.");
    }
  }

  useEffect(() => { void refreshRuns(); }, []);

  useEffect(() => { setStep(0); }, [run]);

  const [provenance, setProvenance] = useState<{training_data?: { rows: number; label_histogram: Record<string, number> }; unavailable?: string}>();
  useEffect(() => {
    if (view !== "dataset" || !run) return;
    let current = true;
    const evidence = data.dspm as { candidates?: { dspm_prediction?: { model_version?: string } }[] } | undefined;
    const model = evidence?.candidates?.find(row => row.dspm_prediction?.model_version)?.dspm_prediction?.model_version;
    setProvenance(undefined);
    if (!model) return;
    void workflow<NonNullable<typeof provenance>>("dspmProvenance", model).then(value => {
      if (current) setProvenance(value);
    }, failure => {
      if (current) setProvenance({ unavailable: String(failure) });
    });
    return () => { current = false; };
  }, [view, run, data.dspm]);

  const frames = data.timeline ?? [];
  const position = Math.min(step, Math.max(0, frames.length - 1));
  const [exports, setExports] = useState<{ run: string; items: ExportEvidence[] }>();
  useEffect(() => {
    if (!run || view !== "final" || !window.adaml) return;
    let current = true;
    void window.adaml.exports("list", run).then(value => {
      if (current && Array.isArray(value)) setExports({ run, items: value as ExportEvidence[] });
    }, () => { if (current) setExports(undefined); });
    return () => { current = false; };
  }, [run, view, data.overview?.status]);
  const [dataset, setDataset] = useState<{ run: string; value: SelectedDataset }>();
  const datasetId = data.state?.data.dataset?.id;
  useEffect(() => {
    if (!run || !datasetId) return;
    let current = true;
    void workflow<SelectedDataset>("dataset", run).then(value => {
      if (current && value) setDataset({ run, value });
    }, () => undefined);
    return () => { current = false; };
  }, [run, datasetId]);
  const metadata = dataset?.run === run ? dataset.value : undefined;
  const exported = exports?.run === run ? exports.items : undefined;
  const agentStatus = (id: string) => readable(data.state?.agents?.[id]?.status ?? (data.overview?.status === "completed" ? "Unavailable" : "Pending"));
  const badges: Record<View, string> = {
    workflow: readable(data.overview?.status), dataset: agentStatus("dataset"), processing: agentStatus("data_engineering"),
    pipeline: agentStatus("training"), correction: readable(data.state?.data.correction_history?.at(-1)?.status ?? (data.overview?.status === "completed" ? "Not applicable" : "Pending")),
    final: agentStatus("evaluation"),
  };
  const details: Record<View, string[]> = {
    workflow: ["overview", "agents", "communications", "state_history", "decisions", "timeline", "replay"],
    dataset: ["dspm"], processing: [], pipeline: ["training"], correction: ["decisions"], final: ["artifacts"],
  };
  const section = (technical = false) => {
    switch (view) {
      case "workflow": return <WorkflowSummary technical={technical} data={data} />;
      case "dataset": return <DatasetSummary technical={technical} data={data} metadata={metadata} />;
      case "processing": return <ProcessingSummary technical={technical} data={data} />;
      case "pipeline": return <PipelineSummary technical={technical} data={data} />;
      case "correction": return <CorrectionSummary technical={technical} data={data} />;
      case "final": return <FinalSummary technical={technical} data={data} exports={exported} metadata={metadata} />;
    }
  };
  const evidenceByView = {
    workflow: { agents: data.agents, state: data.state, transitions: data.state_history, communications: data.communications, timeline: data.timeline, decisions: data.decisions },
    dataset: { dataset: metadata?.dataset ?? data.state?.data.dataset, search: data.dspm, provenance },
    processing: { inputs: data.agents?.data_engineering, profile: data.training?.["dataset_profile.json"],
      split: data.training?.["pipeline_split.json"], preprocessing: data.training?.["preprocessing_report.json"], features: data.training?.["feature_report.json"] },
    pipeline: data.training, correction: data.state?.data.correction_history,
    final: { evaluation: data.training?.["evaluation_report.json"], development: data.state?.data.development, exports: exported, artifacts: data.artifacts },
  };
  const source: Record<View, string> = {
    workflow: "backend/app/orchestrator/manager.py · WorkflowManager; backend/app/agents/workflow_agents.py · Agents",
    dataset: "backend/app/dspm/features.py · calculate; backend/app/dspm/model_explain.py · explain, shap_values",
    processing: "backend/app/ml_engine/preprocessing.py · build_pipeline; backend/app/ml_engine/engine.py · split",
    pipeline: "backend/app/ml_engine/training.py · compare; backend/app/ml_engine/pipeline_assessment.py · score; backend/app/ml_engine/engine.py · run",
    correction: "backend/app/orchestrator/correction.py · diagnose_worker, plan; backend/app/orchestrator/manager.py · WorkflowManager",
    final: "backend/app/ml_engine/evaluation.py · classify, regress, cluster; backend/app/project_export.py · create_export",
  };
  return <main className="mx-auto max-w-7xl space-y-4 p-6">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <h2 className="text-2xl font-semibold">Developer Console</h2>
      <button className="rounded border border-slate-600 px-3 py-2" onClick={close}>Back to workspace</button>
    </div>
    <div className="flex flex-wrap items-center gap-3">
      <label className="flex items-center gap-2">Workflow
        <select className="max-w-full rounded border border-slate-600 p-2" value={run} onChange={event => setRun(event.target.value)}>
          <option value="">Choose a run</option>
          {run && !runs.some(item => item.run_id === run) && <option value={run}>{data.overview?.prompt ?? "Selected historical workflow"}</option>}
          {runs.map(item => <option key={item.run_id} value={item.run_id}>{item.prompt ?? item.run_id} · {readable(item.status)}</option>)}
        </select>
      </label>
      <button className="rounded border border-slate-600 px-3 py-2" onClick={() => void refreshRuns()}>Refresh runs</button>
      {hasOlder && <button className="rounded border border-slate-600 px-3 py-2" onClick={() => void refreshRuns(runs.length)}>Load older runs</button>}
    </div>
    {(fault || evidence.error) && <p role="alert">{fault || evidence.error}</p>}
    <nav className="flex flex-wrap gap-2" aria-label="Inspection views">
      {views.map(([id, label]) => <button key={id} aria-current={view === id ? "page" : undefined}
        className={`rounded border px-3 py-2 text-sm ${view === id ? "border-blue-400 bg-blue-950" : "border-slate-700"}`}
        onClick={() => setView(id)}>{label}<small className="block muted">{badges[id]}</small></button>)}
    </nav>
    {run && !data.overview && !fault && !evidence.error && <p role="status">Loading execution records…</p>}
    {data.overview && <section className="surface stack" key={run + view}>
      <h2>{views.find(([id]) => id === view)?.[1]}</h2>
      {section()}
      <Disclosure title="View Technical Explanation">{() => <div className="stack">{section(true)}
        {view === "dataset" && provenance && <details><summary>DSPM training provenance</summary>
          {provenance.training_data ? <div aria-label="Training label distribution">
            <p>{provenance.training_data.rows} recorded training rows</p>
            {Object.entries(provenance.training_data.label_histogram ?? {}).map(([bin, count]) => <div className="row-between" key={bin}>
              <span>{bin}�{Number(bin) + 9}</span><meter min={0} max={provenance.training_data!.rows} value={count} /><span>{count}</span>
            </div>)}
          </div> : <p>{provenance.unavailable}</p>}
          <details><summary>Recorded training provenance</summary><pre className="overflow-auto">{JSON.stringify(provenance, null, 2)}</pre></details>
        </details>}
      </div>}</Disclosure>
      <Disclosure title="View Execution Evidence" initial={replay && view === "workflow"}>{() => <>
        <p><strong>Current implementation</strong> · {source[view]}</p>
        {details[view].map(id => <details key={id} open={id === "replay" && replay ? true : undefined}><summary>{readable(id)}</summary>
          <InspectionSummary view={id} data={data} />
          {id === "communications" && <Communication links={data.communication_graph ?? []} />}
          {id === "replay" && frames.length > 0 && <div className="stack">
            <div className="flex items-center gap-3"><button disabled={position === 0} onClick={() => setStep(position - 1)}>Previous</button>
              <span aria-live="polite">Step {position + 1} of {frames.length}</span>
              <button disabled={position === frames.length - 1} onClick={() => setStep(position + 1)}>Next</button></div>
            <p><EventSummary event={frames[position]} /></p>
          </div>}
        </details>)}
        <details><summary>Raw records</summary><pre className="max-h-[65vh] overflow-auto whitespace-pre-wrap text-xs">{JSON.stringify(evidenceByView[view], null, 2) ?? "No evidence recorded."}</pre></details>
      </>}</Disclosure>
    </section>}
  </main>;
}
