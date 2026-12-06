/** Presents the next user decision in a four-step workspace driven by saved workflow state. */
import type { ReactNode } from "react";
import type { Snapshot } from "../services/workflows";

export function workflowStep(snapshot?: Snapshot) {
  if (!snapshot || snapshot.state.pending?.kind === "requirements") return 0;
  if (snapshot.overview.status === "completed" || snapshot.state.data.selected_model) return 3;
  return snapshot.state.data.dataset ? 2 : 1;
}

const steps = ["Describe the task", "Choose data", "Train", "Review and export"];
const instructions = [
  "Describe what you want to predict or discover, then confirm the task.",
  "Upload a CSV or search public datasets. Check the suggested column if needed.",
  "Select Train model to prepare your data and train on this computer.",
  "Review the results and export a standalone project.",
];

export function GuidedWorkspace({ snapshot, conversation, activity, dataset, error }: {
  snapshot?: Snapshot; conversation: ReactNode; activity: ReactNode; dataset: ReactNode; error?: string;
}) {
  const step = workflowStep(snapshot);
  const recovery = snapshot && ["failed", "paused", "running", "created"].includes(snapshot.overview.status);
  return <main className="guided-workspace stack">
    <ol className="guided-steps" aria-label="Project progress">
      {steps.map((name, index) => <li key={name} aria-current={index === step ? "step" : undefined}>
        <span>{index + 1}</span> {name}
      </li>)}
    </ol>
    <header><h2>{steps[step]}</h2><p className="muted">{instructions[step]}</p></header>
    <section className="surface guided-conversation" aria-label="Conversation" hidden={step !== 0 && !recovery && !error}>
      {conversation}
    </section>
    {activity}
    <section className="surface" aria-label="Dataset workspace" hidden={step !== 1}>{dataset}</section>
  </main>;
}
