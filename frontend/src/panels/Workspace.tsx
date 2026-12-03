/** Presents the three Phase 1 workspace panels and their current empty states. */
import type { ReactNode } from "react";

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
  return (
    <main className="workspace">
      <Panel title="Conversation">
        <EmptyState icon="◫" title="No messages yet">
          Project prompts and requirements will appear here when conversation is available.
        </EmptyState>
      </Panel>
      <Panel title="Live agent activity">
        <EmptyState icon="∿" title="No agent run yet">
          Progress, clarification questions, and agent outputs will appear here during a run.
        </EmptyState>
      </Panel>
      <Panel title="Dataset workspace">
        <EmptyState icon="▦" title="No dataset selected">
          Dataset preview, column types, and validation will appear here when a CSV is available.
        </EmptyState>
      </Panel>
    </main>
  );
}
