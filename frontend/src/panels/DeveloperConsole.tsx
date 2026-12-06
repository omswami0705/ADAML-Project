/** Presents a separate read-only ADAML console with live trace refresh and recorded replay. */
import { useEffect, useState } from "react";
import { workflow } from "../services/workflows";
import { useWorkflow } from "../hooks/useWorkflow";

import { EventSummary, InspectionSummary, readable, type Inspection } from "./InspectionSummary";

const views = [
  ["overview", "Workflow overview"], ["communications", "Agent communication"], ["agents", "Agent inspector"],
  ["state_history", "Shared state"], ["artifacts", "Artifact lineage"], ["decisions", "Decision inspector"],
  ["dspm", "DSPM inspector"], ["training", "Training and evaluation"], ["timeline", "Execution timeline"],
  ["replay", "Workflow replay"],
] as const;

type Run = { run_id: string; status: string };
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

export function DeveloperConsole({ close, initialRun = "", replay = false, shared }: { close: () => void; initialRun?: string; replay?: boolean; shared?: unknown }) {
  const [runs, setRuns] = useState<Run[]>([]);
  const [run, setRun] = useState(initialRun);
  const [view, setView] = useState<View>(replay ? "replay" : "overview");
  const evidence = useWorkflow(run === initialRun ? "" : run);
  const data = ((run === initialRun ? shared : evidence.snapshot) ?? {}) as Snapshot;
  const [fault, setFault] = useState("");
  const [step, setStep] = useState(0);

  async function refreshRuns() {
    try {
      setFault("");
      const found = await window.adaml?.inspectRuns();
      setRuns(found ?? []);
      if (!run && found?.length) setRun(found[0].run_id);
    } catch {
      setFault("The local inspection API is unavailable.");
    }
  }

  useEffect(() => { void refreshRuns(); }, []);

  useEffect(() => { setStep(0); }, [run]);

  const [provenance, setProvenance] = useState<{training_data?: { rows: number; label_histogram: Record<string, number> }; unavailable?: string}>();
  useEffect(() => {
    if (view !== "dspm") return;
    let current = true;
    const evidence = data.dspm as { candidates?: { dspm_prediction?: { model_version?: string } }[] } | undefined;
    const model = evidence?.candidates?.find(row => row.dspm_prediction?.model_version)?.dspm_prediction?.model_version;
    setProvenance(undefined);
    void workflow<NonNullable<typeof provenance>>("dspmProvenance", model).then(value => {
      if (current) setProvenance(value);
    }, failure => {
      if (current) setProvenance({ unavailable: String(failure) });
    });
    return () => { current = false; };
  }, [view, data.dspm]);

  const frames = data.timeline ?? [];
  const position = Math.min(step, Math.max(0, frames.length - 1));
  const current = view === "replay" ? frames[position] : data[view];
  return <main className="mx-auto max-w-7xl space-y-4 p-6">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <h2 className="text-2xl font-semibold">Developer Console</h2>
      <button className="rounded border border-slate-600 px-3 py-2" onClick={close}>Back to workspace</button>
    </div>
    <div className="flex flex-wrap items-center gap-3">
      <label className="flex items-center gap-2">Workflow
        <select className="max-w-full rounded border border-slate-600 p-2" value={run} onChange={event => setRun(event.target.value)}>
          <option value="">Choose a run</option>
          {runs.map(item => <option key={item.run_id} value={item.run_id}>{item.run_id} · {item.status}</option>)}
        </select>
      </label>
      <button className="rounded border border-slate-600 px-3 py-2" onClick={() => void refreshRuns()}>Refresh runs</button>
    </div>
    {(fault || evidence.error) && <p role="alert">{fault || evidence.error}</p>}
    <nav className="flex flex-wrap gap-2" aria-label="Inspection views">
      {views.map(([id, label]) => <button key={id} aria-current={view === id ? "page" : undefined}
        className={`rounded border px-3 py-2 text-sm ${view === id ? "border-blue-400 bg-blue-950" : "border-slate-700"}`}
        onClick={() => setView(id)}>{label}</button>)}
    </nav>
    <InspectionSummary key={run + view} view={view} data={data} />
    {view === "dspm" && <details className="surface"><summary>DSPM training provenance</summary>
      {provenance?.training_data && <div aria-label="Training label distribution">
        <p>{provenance.training_data.rows} training rows</p>
        {Object.entries(provenance.training_data.label_histogram).map(([bin, count]) => <div className="row-between" key={bin}>
          <span>{bin}–{Number(bin) + 9}</span><meter min={0} max={provenance.training_data!.rows} value={count} /> <span>{count}</span>
        </div>)}
      </div>}
      {provenance?.unavailable && <p>{provenance.unavailable}</p>}
      <details><summary>Training records</summary><pre>{JSON.stringify(provenance, null, 2)}</pre></details>
    </details>}
    {view === "communications" && <details className="surface"><summary>Agent communication graph</summary>
      <Communication links={data.communication_graph ?? []} />
    </details>}
    {view === "replay" && frames.length > 0 && <section className="surface stack">
      <div className="flex items-center gap-3">
        <button className="button" disabled={position === 0} onClick={() => setStep(position - 1)}>Previous</button>
        <span aria-live="polite">Step {position + 1} of {frames.length}</span>
        <button className="button" disabled={position === frames.length - 1} onClick={() => setStep(position + 1)}>Next</button>
      </div>
      <p><EventSummary event={frames[position]} /></p>
    </section>}
    <details key={view + run} className="surface"><summary>Raw details</summary>
      <pre className="max-h-[70vh] overflow-auto p-4 text-xs whitespace-pre-wrap">
        {current == null ? "No recorded evidence is available for this view." : JSON.stringify(view === "state_history" ? { current: data.state, changes: current } : current, null, 2)}
      </pre>
    </details>
  </main>;
}
