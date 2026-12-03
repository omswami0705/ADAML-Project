/** Mounts the React desktop shell and presents real backend connection indicators. */
import { createRoot } from "react-dom/client";
import { useConnection } from "./hooks/useConnection";
import { Workspace } from "./panels/Workspace";
import "./styles.css";

function Desktop() {
  const { api, activity } = useConnection();
  return (
    <>
      <header className="topbar">
        <div className="flex items-center gap-3">
          <span className="brand-mark" aria-hidden="true">A</span>
          <h1>ADAML</h1>
        </div>
        <div className="flex flex-wrap gap-2" aria-live="polite">
          <span className="status" data-connected={api === "Connected"}>API · {api}</span>
          <span className="status" data-connected={activity === "Connected"}>WebSocket · {activity}</span>
        </div>
      </header>
      <Workspace />
    </>
  );
}

createRoot(document.getElementById("root")!).render(<Desktop />);
