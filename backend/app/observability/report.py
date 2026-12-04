"""Render measured workflow plots, directed lineage diagrams and a local faculty HTML export."""
import base64
import json
from collections import Counter
from html import escape
from time import perf_counter

import plotly.graph_objects as go

from ..dspm.visualization import plt, render, trace
from ..ml_engine.engine import write_json


def chart_data(data):
    events = data["timeline"]
    finished = [event for event in events if event["event_type"] == "workflow.agent.finished"]
    titles = [f'{row["sequence_number"]} {row["agent_id"]}' for row in finished]
    durations = [row["payload"]["seconds"] for row in finished]
    artifact_output = Counter(item["producer"] for item in data["artifacts"])
    artifact_input = Counter(consumer["agent"] for item in data["artifacts"] for consumer in item["consumers"])
    calls = Counter(row["payload"]["tool_name"] for row in data["tools"] if row["event_type"].endswith((".completed", ".failed")))
    llm = Counter(row["evidence"].get("inference_statistics.json", {}).get("model") for row in data["llm_invocations"])
    llm.pop(None, None)
    failures = Counter(row["agent_id"] for row in events if row["status"] == "failed" or "retrying" in row["event_type"])
    changes = Counter(row["agent_id"] for row in data["state_history"] for _ in row["payload"]["changes"])
    candidates = (data["dspm"] or {}).get("candidates", [])
    scores = [(row["metadata"]["name"] + " " + row["metadata"]["dataset_id"], row["ranking_score"])
              for row in candidates if row.get("ranking_score") is not None]
    explanation = next((row["dspm_prediction"] for row in candidates if row.get("dspm_prediction")), None)
    metrics = data["training"].get("evaluation_report.json", {}).get("metrics", {})
    scalar_metrics = {key: value for key, value in metrics.items() if isinstance(value, (int, float)) and not isinstance(value, bool)}
    vertices = sorted({item[key] for item in data["communication_graph"] for key in ("source", "target")})
    cells = {(item["source"], item["target"]): item["count"] for item in data["communication_graph"]}

    def setup(title, ylabel, series, kind="bar"):
        return {"title": title, "x_label": "Observed stage, agent or measure", "y_label": ylabel, "series": series, "kind": kind}

    def counts(values):
        return [trace("Observed", list(values), list(values.values()))] if values else []

    def timed(values):
        return [trace("Observed", titles, values)] if titles else []

    return {
        "agent_duration": setup("Measured agent durations", "Seconds", timed(durations)),
        "execution_timeline": setup("Agent finish events in recorded sequence", "Stage duration (seconds)", timed(durations)),
        "tool_invocations": setup("Completed or failed deterministic calls", "Calls", counts(calls)),
        "llm_invocations": setup("Recorded local LLM calls", "Calls", counts(llm)),
        "artifact_production": setup("Registered artifact producers", "Artifacts", counts(artifact_output)),
        "artifact_consumption": setup("Observed artifact reads", "Field reads", counts(artifact_input)),
        "state_changes": setup("Changed top-level state fields", "Field changes", counts(changes)),
        "communication_matrix": {**setup("Recorded field handoffs by agent", "Sender", [{"x": vertices, "y": vertices, "z":
                               [[cells.get((source, target), 0) for target in vertices] for source in vertices]}] if vertices else [], "heatmap"),
                               "color_range": [0, max(cells.values(), default=1)], "color_label": "Observed field reads"},
        "resource_timeline": setup("Backend memory at agent completion", "MiB RSS", timed([row["payload"]["rss_bytes"]/1024**2 for row in finished])),
        "workflow_time_breakdown": setup("Total observed time by agent", "Seconds",
            counts({name: sum(row["payload"]["seconds"] for row in finished if row["agent_id"] == name)
                    for name in sorted({row["agent_id"] for row in finished})})),
        "error_and_retry": setup("Observed failures and retries", "Events", counts(failures)),
        "dataset_suitability": setup("Recorded dataset scores (see model readiness in evidence)", "Score points",
                                    [trace("Recorded scores", *zip(*scores))] if scores else []),
        "shap_contributions": setup("Recorded signed TreeSHAP contributions", "Score points",
                                     counts(explanation["aggregated_contributions"]) if explanation else []),
        "ml_evaluation": setup("Recorded evaluation metrics", "Metrics in their original units", counts(scalar_metrics)),
    }


def network(folder, name, title, edges, labels):
    if not edges:
        return {"status": "unavailable", "reason": "No observed edges for this run."}
    nodes = list(dict.fromkeys(value for edge in edges for value in (edge["source"], edge["target"])))
    positions = {key: (index % 6, -(index // 6)) for index, key in enumerate(nodes)}
    fig, axis = plt.subplots(figsize=(12, max(3.5, len(nodes) / 4)), layout="constrained")
    chart = go.Figure()
    for edge in edges:
        x, y = positions[edge["source"]]
        a, b = positions[edge["target"]]
        axis.annotate("", xy=(a,b), xytext=(x,y), arrowprops={"arrowstyle":"->", "color":"#64748b","alpha":.6,"shrinkA":8,"shrinkB":8})
        chart.add_scatter(x=[x,a], y=[y,b], mode="lines", showlegend=False, line={"color":"#64748b"})
    x, y = zip(*(positions[node] for node in nodes))
    names = [labels.get(node, node).replace("_", " ") for node in nodes]
    axis.scatter(x, y, color="#2563eb", s=45, zorder=3)
    for label, xx, yy in zip(names, x, y, strict=True):
        axis.annotate(label[:32], (xx, yy), xytext=(0,-14), textcoords="offset points", ha="center", fontsize=7)
    axis.set_title(title)
    axis.margins(.18)
    axis.axis("off")
    chart.add_scatter(x=x, y=y, text=names, mode="markers+text", textposition="bottom center", showlegend=False)
    chart.update_layout(title=title)
    fig.savefig(folder / "visualizations" / f"{name}.png", dpi=150)
    plt.close(fig)
    write_json(folder / "visualization_json" / f"{name}.json", {"nodes": dict(zip(nodes,names,strict=True)), "edges": edges, "plotly": json.loads(chart.to_json())})
    return {"status":"generated","png":f"visualizations/{name}.png","json":f"visualization_json/{name}.json"}


def export(run_directory, data):
    tick = perf_counter()
    folder = run_directory / "inspection"
    if folder.resolve() != folder:
        raise ValueError("Unsafe inspection export directory.")
    folder.mkdir(exist_ok=True)
    for name in ("visualizations", "visualization_json"):
        directory = folder / name
        if directory.resolve() != directory:
            raise ValueError("Unsafe visualization directory.")
        directory.mkdir(exist_ok=True)
    charts = render(folder, chart_data(data), data["overview"]["run_id"])
    labels = {item["id"]: item["reference"].split("/")[-1] for item in data["artifacts"]}
    charts["agent_communication_network"] = network(folder, "agent_communication_network", "Observed agent communication", data["communication_graph"], {})
    charts["artifact_lineage"] = network(folder, "artifact_lineage", "Observed artifact production and consumption", data["data_flow"], labels)
    charts["data_flow_graph"] = network(folder, "data_flow_graph", "Execution data flow", [edge for edge in data["data_flow"] if edge["kind"] == "consumed"] + data["communication_graph"], labels)
    write_json(folder / "visualizations.json", charts)
    write_json(folder / "communication_graph.json", data["communication_graph"])
    write_json(folder / "artifact_lineage.json", {"artifacts": data["artifacts"], "edges": data["data_flow"]})
    write_json(folder / "execution_timeline.json", data["timeline"])
    write_json(folder / "measurements.json", {**data["statistics"], "export_seconds": perf_counter()-tick})
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>ADAML Agent Communication and Traceability</title>',
             '<style>body{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#17324b}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef3f8;padding:1rem}img{width:100%}details{margin:1rem 0}</style>',
             "<h1>ADAML Agent Communication and Traceability</h1><p>Eight local stages pass structured evidence through LangGraph. This report shows saved events and does not rerun the workflow.</p>"]
    for key in ("overview","agents","communications","artifacts","state_history","decisions","dspm","tools","llm_invocations","training","statistics"):
        parts.extend([f"<details><summary>{escape(key.replace('_',' ').title())}</summary><pre>", escape(json.dumps(data[key],ensure_ascii=False,indent=2)), "</pre></details>"])
    parts.append("<h2>Observed graphs</h2>")
    for key, chart in charts.items():
        title = escape(key.replace("_", " ").title())
        if chart["status"] == "generated":
            encoded = base64.b64encode((folder / chart["png"]).read_bytes()).decode()
            parts.append(f'<figure><img src="data:image/png;base64,{encoded}" alt="{title}"><figcaption>{title}</figcaption></figure>')
        else:
            parts.append(f"<p>{title} · {escape(chart['reason'])}</p>")
    parts.append("</html>")
    html = "\n".join(parts)
    path = folder / "ADAML_Agent_Communication_and_Traceability_Report.html"
    if path.resolve() != path:
        raise ValueError("Unsafe faculty report path.")
    path.write_text(html, encoding="utf-8")
    return html
