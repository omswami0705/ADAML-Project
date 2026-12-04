/** Mounts the desktop shell and coordinates local preferences with persisted backend runs. */
import { createRoot } from "react-dom/client";
import { lazy, Suspense, useEffect, useState } from "react";
import { History, LayoutDashboard, Plus, Settings2, Terminal, GraduationCap, Workflow } from "lucide-react";
import { useConnection } from "./hooks/useConnection";
import { useWorkflow } from "./hooks/useWorkflow";
import { Workspace } from "./panels/Workspace";
import { Conversation } from "./panels/Conversation";
import { DatasetWorkspace } from "./panels/DatasetWorkspace";
import { Activity } from "./panels/Activity";
import { workflow, label, active, type Evidence, type Run } from "./services/workflows";
import "./styles.css";

const DeveloperConsole = lazy(() => import("./panels/DeveloperConsole").then(module => ({ default: module.DeveloperConsole })));
const defaults = { light: false, search: false, use_llm: false, optimize: false };
type Preferences = typeof defaults;
type Page = "workspace" | "history" | "faculty" | "developer" | "settings";
const navigation = [
  ["workspace", "Workspace", LayoutDashboard], ["history", "History", History], ["faculty", "Faculty mode", GraduationCap],
  ["developer", "Developer Console", Terminal], ["settings", "Settings", Settings2],
] as const;

function readPreferences(): Preferences {
  try {
    const stored = JSON.parse(localStorage.getItem("adaml.preferences") ?? "{}");
    return Object.fromEntries(Object.entries(defaults).map(([key, value]) => [key, typeof stored?.[key] === "boolean" ? stored[key] : value])) as Preferences;
  } catch { return defaults; }
}

/** Load the full evidence only when a history entry is expanded. */
function HistoryDetails({ id }: { id: string }) {
  const { snapshot, error } = useWorkflow(id);
  if (error) return <p role="alert">{error}</p>;
  if (!snapshot) return <p role="status">Loading project details…</p>;
  const { requirements, dataset, profile, selected_model } = snapshot.state.data;
  const dates = snapshot.timeline.map(event => event.timestamp);
  return <dl className="history-details">
    <div><dt>Project</dt><dd>{requirements?.project_title ?? "Untitled"}</dd></div>
    <div><dt>Prompt</dt><dd>{snapshot.overview.prompt}</dd></div>
    <div><dt>Created</dt><dd>{dates[0] ? new Date(dates[0]).toLocaleString() : "Unavailable"}</dd></div>
    <div><dt>Last updated</dt><dd>{dates.length ? new Date(dates[dates.length - 1]).toLocaleString() : "Unavailable"}</dd></div>
    <div><dt>Problem type</dt><dd>{requirements?.problem_type ? label(requirements.problem_type) : "Pending"}</dd></div>
    <div><dt>Dataset</dt><dd>{String(profile?.name ?? dataset?.id ?? "Pending")}</dd></div>
    <div><dt>Model</dt><dd>{selected_model ? label(selected_model.algorithm) : "Pending"}</dd></div>
  </dl>;
}

function HistoryPage({ open }: { open: (id: string, destination?: "developer" | "replay") => void }) {
  const [expanded, setExpanded] = useState("");
  const [runs, setRuns] = useState<(Run & { prompt?: string; created_at?: string })[]>();
  const [error, setError] = useState("");
  useEffect(() => {
    let mounted = true;
    void workflow<NonNullable<typeof runs>>("history").then(items => { if (mounted) setRuns(items); }, failure => {
      if (mounted) setError(failure.message);
    });
    return () => { mounted = false; };
  }, []);
  return <main className="page stack"><h2>Project history</h2>
    {error ? <p role="alert">{error}</p> : !runs ? <p role="status">Loading projects…</p> : !runs.length ? <p>Projects you run will appear here.</p> : runs.map(run =>
      <div key={run.run_id} className="surface history-row stack"><button className="history-row row-between" onClick={() => open(run.run_id)} type="button">
        <span><strong>{run.prompt || run.project_id}</strong>{run.created_at && <small>{new Date(run.created_at).toLocaleString()}</small>}</span>
        <span className="status">{label(run.status)}</span></button><div className="actions"><button className="button compact" aria-expanded={expanded === run.run_id} onClick={() => setExpanded(expanded === run.run_id ? "" : run.run_id)}>Details</button><button className="button compact" onClick={() => open(run.run_id, "developer")}>Inspect</button><button className="button compact" onClick={() => open(run.run_id, "replay")}>Replay</button></div>{expanded === run.run_id && <HistoryDetails id={run.run_id} />}</div>
       )}
  </main>;
}

function Settings({ preferences, update, resetLayout, api }: { preferences: Preferences; update: (value: Preferences) => void; resetLayout: () => void; api: string }) {
  const [services, setServices] = useState<{ providers?: { provider: string; status: string }[]; llm?: Evidence }>({});
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    let mounted = true;
    void Promise.allSettled([workflow<NonNullable<typeof services.providers>>("providers"), workflow<Evidence>("llm")]).then(([providers, llm]) => {
      if (mounted) { setServices({ providers: providers.status === "fulfilled" ? providers.value : undefined, llm: llm.status === "fulfilled" ? llm.value : undefined }); setLoading(false); }
    });
    return () => { mounted = false; };
  }, []);
  return <main className="page stack"><h2>Settings</h2>
    <section className="surface stack"><h3>Appearance and workflow defaults</h3>
      {([["light", "Light theme"], ["search", "Search public dataset providers"], ["use_llm", "Use configured LLM"], ["optimize", "Tune model hyperparameters"]] as const).map(([key, title]) =>
        <label className="row-between" key={key}>{title}<input type="checkbox" checked={preferences[key]} onChange={event => update({ ...preferences, [key]: event.target.checked })} /></label>)}
    </section>
    <button className="button" onClick={resetLayout}>Reset panel layout</button><section className="surface stack"><h3>Backend services</h3><p>Backend {api.toLowerCase()}</p>
      <p className="muted">Provider credentials and backend resource limits are configured in the backend environment.</p>
      {loading ? <p role="status">Checking services…</p> : <>
                <p>Ollama {services.llm?.available ? "connected" : "unavailable"}</p>
        {Array.isArray(services.llm?.models) && services.llm.models.map((model: { model: string; installed: boolean }) =>
          <div className="row-between" key={model.model}><span>{model.model}</span><span className="status">{model.installed ? "Installed" : "Not installed"}</span></div>)}
        {services.providers?.length ? services.providers.map(provider => <div className="row-between" key={provider.provider}><span>{provider.provider}</span><span className="status">{label(provider.status)}</span></div>) : <p>Dataset provider status unavailable.</p>}
      </>}
    </section>
  </main>;
}

function Desktop() {
  const { api, activity } = useConnection();
  const [page, setPage] = useState<Page>("workspace");
  const [replay, setReplay] = useState(false);
  const [preferences, setPreferences] = useState(readPreferences);
  const [run, setRun] = useState("");
  const [dataset, setDataset] = useState<DatasetRecord>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [project, setProject] = useState(0);
  const [layout, setLayout] = useState(0);
  const { snapshot, error: evidenceError, refresh } = useWorkflow(run);
  useEffect(() => {
    document.documentElement.dataset.theme = preferences.light ? "light" : "dark";
    try { localStorage.setItem("adaml.preferences", JSON.stringify(preferences)); } catch { /* Session settings remain available. */ }
  }, [preferences]);

  async function start(prompt: string) {
    setError("");
    setBusy(true);
    try {
      const result = await workflow<Run>("start", undefined, {
        prompt, use_llm: preferences.use_llm, optimize: preferences.optimize, search: preferences.search, dataset_id: dataset?.ready ? dataset.id : null,
      });
      setRun(result.run_id);
      return true;
    } catch (failure) { setError(failure instanceof Error ? failure.message : "Could not start the workflow."); return false; }
    finally { setBusy(false); }
  }
  async function action(operation: string, payload?: Evidence) {
    setError("");
    setBusy(true);
    try { await workflow(operation, run, payload, snapshot?.state.pending?.id); refresh(); }
    catch (failure) { setError(failure instanceof Error ? failure.message : "The workflow action failed."); }
    finally { setBusy(false); }
  }
  function newProject() {
    if (active(snapshot?.overview.status) && !window.confirm("Start a new project? Your current workflow remains available in History.")) return;
    setRun(""); setDataset(undefined); setError(""); setProject(current => current + 1); setPage("workspace");
  }

  return <>
    <header className="topbar">
      <div className="brand"><span className="brand-mark"><Workflow size={20} /></span><div><h1>ADAML</h1><small>Local ML workbench</small></div></div>
      <nav aria-label="Desktop navigation">{navigation.map(([id, title, Icon]) =>
        <button key={id} className="nav-button" aria-current={page === id ? "page" : undefined} onClick={() => { setReplay(false); setPage(id); }}>
          <Icon size={16} /><span>{title}</span></button>)}</nav>
      <button className="button primary" disabled={busy} onClick={newProject}><Plus size={17} /> New project</button>
    </header>
    <div className="app-content">
      <div className="workspace-host" hidden={page !== "workspace"}><Workspace key={project} resetToken={layout}>
        <Conversation snapshot={snapshot} busy={busy || (!!run && !snapshot && !evidenceError)} error={error || evidenceError} start={start} action={action} />
        <Activity key={run} snapshot={snapshot} dataset={dataset} busy={busy} submit={payload => void action("answer", payload)} />
        <DatasetWorkspace onDataset={setDataset} />
      </Workspace></div>
      {page === "history" && <HistoryPage open={(id, destination) => { setRun(id); setDataset(undefined); setError(""); setProject(current => current + 1); setReplay(destination === "replay"); setPage(destination ? "developer" : "workspace"); }} />}
      {page === "faculty" && <main className="page stack"><h2>Faculty demonstration</h2>
        {!run && <button className="button" onClick={() => setPage("history")}>Choose a saved project</button>}
        {evidenceError && <p role="alert">{evidenceError}</p>}
        <Activity key={run} snapshot={snapshot} busy={false} submit={() => undefined} faculty />
      </main>}
      {page === "settings" && <Settings preferences={preferences} update={setPreferences} api={api} resetLayout={() => setLayout(value => value + 1)} />}
      {page === "developer" && <Suspense fallback={<p role="status">Loading Developer Console…</p>}><DeveloperConsole initialRun={run} replay={replay} close={() => setPage("workspace")} /></Suspense>}
    </div>
    <footer className="statusbar" aria-label="Application status">
      <span className="connection-dot" data-connected={api === "Connected"} /> API {api}
      <span className="connection-dot" data-connected={activity === "Connected"} /> WebSocket {activity}
      <span className="statusbar-end">{snapshot ? "Workflow " + label(snapshot.overview.status) : "No project open"} · CPU training</span>
    </footer>
  </>;
}

createRoot(document.getElementById("root")!).render(<Desktop />);
