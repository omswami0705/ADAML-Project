/** Shows project prompts and backend messages alongside the workflow composer. */
import { useEffect, useRef, useState } from "react";
import { ArrowUp, Copy, MessageSquare, Square } from "lucide-react";
import Markdown from "react-markdown";
import { active, label, type Snapshot } from "../services/workflows";

export function Conversation({ snapshot, busy, error, start, action }: {
  snapshot?: Snapshot; busy: boolean; error: string; start: (prompt: string) => Promise<boolean>;
  action: (operation: string) => Promise<void>;
}) {
  const [draft, setDraft] = useState("");
  const [notice, setNotice] = useState("");
  const end = useRef<HTMLDivElement>(null);
  const status = snapshot?.overview.status;
  const event = snapshot?.timeline.find(entry => entry.event_type === "workflow.created") ?? snapshot?.timeline[0];
  const messages = snapshot ? [
    { role: "You", text: snapshot.overview.prompt, time: event?.timestamp },
    ...(snapshot.state.data.requirements ? [{
      role: "Requirement agent", text: snapshot.state.data.requirements.project_title ?? "Requirements recorded",
      time: snapshot.timeline.find(entry => entry.agent_id === "requirements" && entry.event_type.endsWith(".finished"))?.timestamp,
    }] : []),
    ...(snapshot.state.interactions ?? []).flatMap(interaction => {
      const answer = interaction.response;
      const answered = snapshot.timeline.find(item => item.event_type === "workflow.interaction.answered" && item.payload?.interaction_id === interaction.id);
      return [
        { role: "Agent question", text: interaction.question, time: answered?.timestamp },
        ...(answer ? [{ role: "Your decision", text: [
          answer.approved ? "Approved" : "Declined",
          typeof answer.problem_type === "string" ? label(answer.problem_type) : null,
          typeof answer.target === "string" ? "Target " + answer.target : null,
          answer.search ? "Search dataset providers" : null,
          answer.synthetic ? "Use synthetic data" : null,
        ].filter(Boolean).join(" · "), time: answered?.timestamp }] : []),
      ];
    }),
    ...(snapshot.state.pending ? [{ role: "Agent question", text: snapshot.state.pending.question, time: snapshot.timeline.at(-1)?.timestamp }] : []),
    ...(!active(status) && status ? [{ role: "Workflow", text: snapshot.overview.error || "Run " + label(status) + ".", time: snapshot.timeline.at(-1)?.timestamp }] : []),
  ] : [];
  const messageCount = messages.length;
  useEffect(() => end.current?.scrollIntoView?.({ block: "nearest" }), [messageCount, status]);
  async function send() {
    const prompt = draft.trim();
    if (prompt && !busy && !active(status) && await start(prompt)) setDraft("");
  }
  return <div className="conversation">
    <div className="chat-log stack" role="log" aria-label="Conversation messages">
      {!messages.length && <div className="empty-state">
        <span className="empty-icon"><MessageSquare size={22} /></span><h3>Start with a project idea</h3>
        <p>Describe what you want to learn or predict. The agents will help you define the task and find data.</p>
        <button className="button compact" onClick={() => setDraft("Build a classification model for Iris species using a public dataset.")}>Try an Iris project</button>
      </div>}
      {messages.map(({ role, text, time }, index) => <article className="chat-message surface" key={role + index}>
        <div className="row-between"><strong>{role}</strong><button type="button" className="icon-button" aria-label={"Copy " + role + " message"}
          onClick={() => void navigator.clipboard.writeText(text).then(() => setNotice("Message copied."), () => setNotice("Clipboard unavailable."))}><Copy size={14} /></button></div>
        {time && <time className="muted" dateTime={time}>{new Date(time).toLocaleString()}</time>}
        <Markdown skipHtml disallowedElements={["a", "img"]} unwrapDisallowed>{text}</Markdown>
      </article>)}
      <div ref={end} />
    </div>
    <form className="composer" onSubmit={event => { event.preventDefault(); void send(); }}>
      {error && <p role="alert">{error}</p>}
      {notice && <p role="status" className="muted">{notice}</p>}
      {status && <p className="muted" role="status">{label(status)}{status === "waiting_for_user" && " · Answer in Live agent activity"}</p>}
      <textarea aria-label="Project prompt" placeholder="Describe an ML project…" maxLength={3000} rows={3} value={draft}
        onChange={event => setDraft(event.target.value)} onKeyDown={event => {
          if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void send(); }
        }} />
      <div className="row-between">
        <small className="muted">Shift+Enter for a new line</small>
        {active(status) ? <button type="button" className="button" disabled={busy} onClick={() => void action("cancel")}><Square size={14} /> Stop</button>
          : <button className="button primary" disabled={busy || !draft.trim()}><ArrowUp size={16} /> Send</button>}
      </div>
      {status === "failed" && <button type="button" className="button" disabled={busy} onClick={() => void action("retry")}>Retry run</button>}
      {status === "paused" && <button type="button" className="button" disabled={busy} onClick={() => void action("resume")}>Resume run</button>}
    </form>
  </div>;
}
