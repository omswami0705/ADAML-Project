/** Presents the ADAML panels and connects CSV actions to observable dataset activity. */
import { useState, type ReactNode } from "react";
import { useDatasetActivity } from "../hooks/useDatasetActivity";
import { DatasetWorkspace } from "./DatasetWorkspace";

function Panel({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="panel" aria-label={title}>
      <h2>{title}</h2>
      {children}
    </section>
  );
}

function EmptyState({ icon, title, children }: {
  icon: string;
  title: string;
  children: ReactNode;
}) {
  return (
    <div className="empty-state">
      <span className="panel-icon" aria-hidden="true">{icon}</span>
      <h3>{title}</h3>
      <p>{children}</p>
    </div>
  );
}

export function Workspace() {
  const [runId, setRunId] = useState<string>();
  const activity = useDatasetActivity(runId);
  return (
    <main className="workspace">
      <Panel title="Conversation">
        <EmptyState icon="◫" title="No messages yet">
          Project prompts and requirements will appear here when conversation is available.
        </EmptyState>
      </Panel>
      <Panel title="Live agent activity">
        {activity.length ? <ol className="space-y-2 p-4 text-sm" aria-live="polite">
          {activity.map((message, index) => <li key={index}>{message}</li>)}
        </ol> : <EmptyState icon="∿" title="No agent run yet">
          Progress, clarification questions, and agent outputs will appear here during a run.
        </EmptyState>}
      </Panel>
      <Panel title="Dataset workspace">
        <DatasetWorkspace onRun={setRunId} />
      </Panel>
    </main>
  );
}
