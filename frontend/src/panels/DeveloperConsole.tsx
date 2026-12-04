/** Presents a separate read-only ADAML console with live trace refresh and recorded replay. */
import { useEffect, useState } from "react";

const views = [
  ["overview", "Workflow overview"], ["communications", "Agent communication"], ["agents", "Agent inspector"],
  ["state_history", "Shared state"], ["artifacts", "Artifact lineage"], ["decisions", "Decision inspector"],
  ["dspm", "DSPM inspector"], ["training", "Training and evaluation"], ["timeline", "Execution timeline"],
  ["replay", "Workflow replay"],
] as const;

type Run = { run_id: string; status: string };
type Link = { source: string; target: string; count: number };
type View = (typeof views)[number][0];
type Snapshot = Partial<Record<View, unknown>> & { timeline?: unknown[]; communication_graph?: Link[]; state?: unknown };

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

export function DeveloperConsole({ close, initialRun = "", replay = false }: { close: () => void; initialRun?: string; replay?: boolean }) {
  const [runs, setRuns] = useState<Run[]>([]);
  const [run, setRun] = useState(initialRun);
  const [view, setView] = useState<View>(replay ? "replay" : "overview");
  const [data, setData] = useState<Snapshot>({});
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

  useEffect(() => {
    if (!run || !window.adaml) return;
    const bridge = window.adaml;
    let disposed = false;
    let terminal = false;
    let cursor = 0;
    let socket: WebSocket | undefined;
    let reconnect: number | undefined;
    let update: number | undefined;
    setData({});
    setStep(0);

    const fetchEvidence = async () => {
      try {
        const result = await bridge.inspectRun(run);
        if (!disposed) {
          setData(result as Snapshot);
          setFault("");
        }
      } catch {
        if (!disposed) setFault("The selected workflow evidence is unavailable.");
      }
    };
    const connect = async () => {
      try {
        const address = new URL(await bridge.socketUrl());
        if (disposed) return;
        address.searchParams.set("inspection_run_id", run);
        address.searchParams.set("after", String(cursor));
        socket = new WebSocket(address);
        socket.onmessage = ({ data: message }) => {
          try {
            const event = JSON.parse(message);
            if (event.type === "inspection.event") {
              cursor = Math.max(cursor, Number(event.sequence_number));
              window.clearTimeout(update);
              update = window.setTimeout(fetchEvidence, 250);
            } else if (event.type === "inspection.status") {
              terminal = ["completed", "cancelled", "failed"].includes(event.status);
              void fetchEvidence();
            }
          } catch {
            if (!disposed) setFault("An inspection event could not be read.");
          }
        };
        socket.onclose = () => {
          if (!disposed && !terminal) reconnect = window.setTimeout(connect, 2500);
        };
      } catch {
        if (!disposed) reconnect = window.setTimeout(connect, 2500);
      }
    };
    void fetchEvidence();
    void connect();
    return () => {
      disposed = true;
      window.clearTimeout(reconnect);
      window.clearTimeout(update);
      socket?.close();
    };
  }, [run]);

  const frames = data.timeline ?? [];
  const current = view === "replay" ? frames[step] : data[view];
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
    {fault && <p className="text-red-300" role="alert">{fault}</p>}
    <nav className="flex flex-wrap gap-2" aria-label="Inspection views">
      {views.map(([id, label]) => <button key={id} aria-current={view === id ? "page" : undefined}
        className={`rounded border px-3 py-2 text-sm ${view === id ? "border-blue-400 bg-blue-950" : "border-slate-700"}`}
        onClick={() => setView(id)}>{label}</button>)}
    </nav>
    {view === "communications" && <Communication links={data.communication_graph ?? []} />}
    {view === "replay" && frames.length > 0 && <label className="flex items-center gap-3">
      Recorded event {step + 1} of {frames.length}
      <input type="range" min={0} max={frames.length - 1} value={step} onChange={event => setStep(Number(event.target.value))} />
    </label>}
    {view === "state_history" && <details><summary>Current shared state</summary>
      <pre className="max-h-80 overflow-auto whitespace-pre-wrap p-3 text-xs">{JSON.stringify(data.state ?? {}, null, 2)}</pre>
    </details>}
    <pre className="max-h-[70vh] overflow-auto rounded border border-slate-700 bg-slate-900 p-4 text-xs whitespace-pre-wrap">
      {current == null ? "No recorded evidence is available for this view." : JSON.stringify(current, null, 2)}
    </pre>
  </main>;
}
