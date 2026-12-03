"""Render local Phase 7 faculty evidence and plots from actual workflow events."""
import base64
import json
from collections import Counter
from html import escape

from ..dspm.visualization import render, trace
from ..ml_engine.jobs import run_directory
from ..ml_engine.engine import write_json
from ..llm.service import sanitize


def report(manager, state):
    folder = run_directory(manager.workspace, state.run_id)
    path = folder / "faculty"
    if path.resolve() != path:
        raise ValueError("Unsafe faculty report directory.")
    path.mkdir(exist_ok=True)
    events = manager.events(state.run_id, limit=1000)
    rows = [event["tool_result"] for event in events if event["operation"] == "workflow.agent.finished"]
    statuses = Counter(row["status"] for row in rows)
    names = [row["agent_id"] for row in rows]
    durations = [row["seconds"] for row in rows]
    stage = [f"{index + 1} {name}" for index, name in enumerate(names)]
    llm = Counter(event["tool_result"].get("model") for event in events if event["operation"] == "llm.request.completed"
                  and event.get("tool_result", {}).get("model"))
    failed = Counter(row["agent_id"] for row in rows if row["status"] == "failed")

    def spec(title, unit, series):
        return {"title": title, "x_label": "Agent, request or stage", "y_label": unit, "series": series, "kind": "bar"}

    measurements = {
        "agent_duration": spec("Observed agent execution duration", "Seconds", [trace("Seconds", stage, durations)] if rows else []),
        "agent_status": spec("Agent execution outcomes", "Events", [trace("Status", statuses, statuses.values())] if statuses else []),
        "tool_distribution": spec("Deterministic tools credited by completed agents", "Tools", [trace("Tools", stage, [len(row["tools"]) for row in rows])] if rows else []),
        "llm_distribution": spec("Observed local model calls", "Calls", [trace("Calls", llm, llm.values())] if llm else []),
        "workflow_timeline": spec("Elapsed work by completed stage sequence", "Cumulative seconds", [trace("Seconds", stage, [sum(durations[:i+1]) for i in range(len(stage))])] if rows else []),
        "resource_usage": spec("Backend process resource samples", "MiB RSS", [trace("RSS", stage, [row["rss_bytes"]/1024**2 for row in rows])] if rows else []),
        "stage_duration": spec("Workflow stage duration", "Seconds", [trace("Seconds", stage, durations)] if rows else []),
        "errors": spec("Recorded agent errors", "Events", [trace("Failures", failed, failed.values())] if failed else []),
    }
    charts = render(path, measurements, str(state.run_id))
    diagram = manager.diagram(state.run_id)
    write_json(path / "workflow_graph.json", diagram)
    (path / "workflow_graph.mmd").write_text(diagram["mermaid"], encoding="utf-8")

    def block(data):
        return "<pre>" + escape(json.dumps(sanitize(data), ensure_ascii=False, indent=2)) + "</pre>"

    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>ADAML Agent Inspector</title>',
            '<style>body{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#17324b}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef3f8;padding:.8rem}figure img{width:100%}details{margin:1rem 0}</style>',
            "<h1>ADAML Agent Inspector</h1>", f"<p>Run {state.run_id} · {escape(manager.status(state.run_id)['status'])}</p>",
            "<h2>Workflow diagram</h2>", block(diagram["mermaid"]),
            "<h2>Agent details and artifact handoffs</h2>", block(state.agents),
            "<details><summary>Shared state</summary>", block(state.model_dump(mode="json")), "</details>",
            "<details><summary>Routing decisions and human responses</summary>", block([event for event in events if event["operation"] in {"workflow.route", "workflow.interaction.answered"}]), "</details>",
            "<h2>Measured execution</h2>"]
    for name, chart in charts.items():
        if chart["status"] == "generated":
            encoded = base64.b64encode((path / chart["png"]).read_bytes()).decode()
            html.append(f'<figure><img alt="{name}" src="data:image/png;base64,{encoded}"><figcaption>{name}</figcaption></figure>')
        else:
            html.append(f"<p>{name}: no observations available for this run.</p>")
    html.extend(["<h2>Artifacts</h2>", block([child.relative_to(folder).as_posix() for child in sorted(folder.glob("*/*")) if child.is_file()]),
                 "</html>"])
    result = "\n".join(html)
    (path / "ADAML_Agent_Inspection_Report.html").write_text(result, encoding="utf-8")
    return result
