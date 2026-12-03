/** Displays real CSV uploads, bounded profile previews and dataset confirmation in ADAML. */
import { useState } from "react";

const tasks = {
  binary_classification: "Binary classification",
  multiclass_classification: "Multiclass classification",
  regression: "Regression",
  clustering: "Clustering",
};

export function DatasetWorkspace({ onRun }: { onRun: (id: string) => void }) {
  const [data, setData] = useState<{ dataset: DatasetRecord; profile: DatasetProfile }>();
  const [task, setTask] = useState("");
  const [target, setTarget] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function upload(file: File) {
    setBusy(true);
    setError("");
    try {
      if (file.size > 64 * 1024 * 1024) throw new Error("Choose a CSV up to 64 MiB.");
      if (!window.adaml) throw new Error("Open ADAML to upload a file.");
      const result = await window.adaml.uploadCsv(file.name, await file.arrayBuffer());
      setData(result);
      setTask("");
      setTarget("");
      onRun(result.dataset.run_id);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "Upload failed.");
    } finally {
      setBusy(false);
    }
  }

  async function confirm() {
    if (!data || !window.adaml) return;
    setBusy(true);
    setError("");
    try {
      const dataset = await window.adaml.confirmCsv(data.dataset.id, task, task === "clustering" ? null : target);
      setData({ ...data, dataset });
      onRun(dataset.run_id);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "Confirmation failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="min-w-0 space-y-3 p-4 text-sm">
      <label className="block">
        <span className="block pb-2">Upload CSV</span>
        <input className="w-full" type="file" accept=".csv,text/csv" disabled={busy} onChange={(event) => {
          const file = event.currentTarget.files?.[0];
          event.currentTarget.value = "";
          if (file) void upload(file);
        }} />
      </label>
      {busy && <p role="status">Processing CSV…</p>}
      {error && <p role="alert" className="text-red-300 break-words">{error}</p>}
      {!data && !busy && <p className="text-slate-400">No dataset selected.</p>}
      {data && <>
        <h3 className="break-words font-semibold">{data.dataset.metadata.name}</h3>
        <p>{data.dataset.metadata.row_count} rows · {data.dataset.metadata.column_count} columns</p>
        <p role="status">{data.dataset.ready ? "Ready for ML" : "Review required"}</p>
        <div className="overflow-auto rounded border border-slate-700">
          <table className="w-full text-xs">
            <caption className="sr-only">Dataset preview</caption>
            <thead><tr>{data.profile.columns.map((name) => <th key={name} className="p-2 text-left">
              {name}<br /><small>{data.profile.dtypes[name]}</small>
            </th>)}</tr></thead>
            <tbody>{data.profile.preview.map((row, index) => <tr key={index}>
              {data.profile.columns.map((name) => <td className="max-w-48 truncate p-2" key={name}>{String(row[name] ?? "")}</td>)}
            </tr>)}</tbody>
          </table>
        </div>
        <label className="block">Task
          <select className="block w-full rounded border border-slate-700 p-1" value={task} onChange={(event) => setTask(event.target.value)}>
            <option value="">Choose a task</option>
            {Object.entries(tasks).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
          </select>
        </label>
        {task && task !== "clustering" && <label className="block">Target column
          <select className="block w-full rounded border border-slate-700 p-1" value={target} onChange={(event) => setTarget(event.target.value)}>
            <option value="">Choose a column</option>
            {data.profile.columns.map((name) => <option key={name}>{name}</option>)}
          </select>
        </label>}
        <button className="rounded border border-slate-500 px-3 py-1 disabled:opacity-50"
          disabled={busy || !task || (task !== "clustering" && !target)} onClick={() => void confirm()}>
          Confirm dataset
        </button>
        {[...data.dataset.validation.errors, ...data.dataset.validation.warnings].slice(0, 10).map((message, index) => (
          <p key={index} className="break-words text-amber-200">{message}</p>
        ))}
      </>}
    </div>
  );
}
