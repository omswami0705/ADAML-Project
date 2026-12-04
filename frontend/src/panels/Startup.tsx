/** Show startup checks from the Electron supervisor and expose an explicit recovery action. */
import { useEffect, useState } from "react";

export function Startup({ onReady }: { onReady: () => void }) {
  const [status, setStatus] = useState<Awaited<ReturnType<NonNullable<Window["adaml"]>["startup"]>>>();
  useEffect(() => {
    let mounted = true;
    let pending = false;
    async function poll() {
      if (pending || !window.adaml) return;
      pending = true;
      try {
        const result = await window.adaml.startup();
        if (!mounted) return;
        setStatus(result);
        if (result.readiness) onReady();
      } catch {
        if (mounted) setStatus({ stage: "Startup failed", error: "The Electron startup bridge is unavailable.", logs: "" });
      } finally { pending = false; }
    }
    void poll();
    const interval = window.setInterval(poll, 500);
    return () => { mounted = false; window.clearInterval(interval); };
  }, [onReady]);
  return <main className="page stack">
    <h1>ADAML</h1>
    <p role="status">{status?.stage ?? "Checking backend"}</p>
    {status?.error && <><p role="alert">{status.error}</p>
      <button className="button" onClick={() => void window.adaml?.startup(true).then(setStatus)}>Retry startup</button>
      {status.logs && <details><summary>Technical logs</summary><pre>{status.logs}</pre></details>}
    </>}
  </main>;
}
