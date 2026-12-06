/** List and inspect generated standalone projects and save ZIPs through the native dialog. */
import { useEffect, useRef, useState } from "react";

const defaults = {
  include_dataset: false, include_model: true, include_notebook: true,
  include_reports: true, include_deployment: false, include_trace: false,
};
const labels = ["Include original dataset", "Fitted model", "EDA notebook", "Evaluation reports", "Local prediction API", "Faculty evidence"];
type Manifest = { export_id: string; zip_bytes: number; algorithm: string; files: { id: number; path: string }[] };

export function ProjectExport({ run }: { run: string }) {
  const [options, setOptions] = useState(defaults);
  const [archives, setArchives] = useState<Manifest[]>([]);
  const [selection, setSelection] = useState("");
  const [preview, setPreview] = useState<{ path: string; content: string }>();
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const running = useRef(false);
  const selected = archives.find(item => item.export_id === selection);
  useEffect(() => {
    let current = true;
    void window.adaml?.exports("list", run).then(value => {
      if (current) setArchives(value as Manifest[]);
    }, failure => { if (current) setError(failure.message); });
    return () => { current = false; };
  }, [run]);

  async function operate(operation: string, fileId?: number) {
    if (running.current || !window.adaml) return;
    running.current = true;
    setError("");
    setStatus(operation === "create" ? "Generating and validating archive…" : "Opening export…");
    try {
      const value = await window.adaml.exports(operation, run, selection, operation === "create" ? options : fileId);
      if (operation === "create") {
        const result = value as Manifest;
        setArchives(previous => [result, ...previous]);
        setSelection(result.export_id);
        setPreview(undefined);
      } else if (operation === "preview") {
        setPreview(value as { path: string; content: string });
      }
      setStatus(operation === "save" ? (value ? "ZIP saved." : "Save cancelled.") : "");
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "Export failed.");
      setStatus("");
    } finally { running.current = false; }
  }

  return <section className="surface stack" aria-label="Standalone project export">
    <h3>Standalone project export</h3>
    <details><summary>Export options</summary>{Object.entries(options).map(([name, value], index) => <label className="row-between" key={name}>{labels[index]}
      <input type="checkbox" checked={value} onChange={event => setOptions({ ...options, [name]: event.target.checked })} />
    </label>)}</details>
    <button className="button primary" disabled={running.current} onClick={() => void operate("create")}>Generate ZIP</button>
    {status && <p role="status">{status}</p>}
    {error && <p role="alert">{error}</p>}
    {!!archives.length && <label>Generated archives<select value={selection} onChange={event => { setSelection(event.target.value); setPreview(undefined); }}>
      <option value="">Choose an archive</option>
      {archives.map(item => <option key={item.export_id} value={item.export_id}>{(item.zip_bytes / 1024).toFixed(1)} KiB · {item.export_id.slice(0, 8)}</option>)}
    </select></label>}
    {selected && <>
      <button className="button" onClick={() => void operate("save")}>Save ZIP</button>
      <details><summary>Generated files</summary><ul>{selected.files.map(file => <li key={file.id}>
        <button className="button compact" onClick={() => void operate("preview", file.id)}>{file.path}</button>
      </li>)}</ul></details>
    </>}
    {preview && <section><h4>{preview.path}</h4><pre>{preview.content}</pre></section>}
  </section>;
}
