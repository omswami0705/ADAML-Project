"""Turn recorded ADAML calls into measured charts and a self-contained faculty inspector."""
import asyncio
import base64
import json
from collections import Counter
from html import escape
from uuid import UUID

from ..dspm.visualization import render, trace
from ..dspm.workflow import read_json
from .service import LLMError, LocalLLM


def records(layer):
    result = []
    for item in layer.cache.list("invocation", limit=250):
        if layer.expired(item):
            continue
        run_id, invocation_id = UUID(item["run_id"]), UUID(item["invocation_id"])
        path = layer.workspace / "runs" / str(run_id) / "llm" / str(invocation_id) / "inference_statistics.json"
        if path.resolve() == path and path.is_file():
            result.append({**item, **read_json(path)})
    return result


def prune_expired(layer):
    """Delete only explicitly owned trace files older than the configured window."""
    allowed = {"input.json", "model_selection.json", "prompt.json", "configuration.json", "response.json",
               "parsed_output.json", "output.json", "validation_report.json", "inference_statistics.json",
               "execution.log", "tool_requests.json", "tool_results.json"}
    count = 0
    offset = 0
    while batch := layer.cache.list("invocation", offset=offset, limit=250):
        removed_in_batch = 0
        for item in batch:
            if not layer.expired(item):
                continue
            run_id, identifier = UUID(item["run_id"]), UUID(item["invocation_id"])
            directory = layer.workspace / "runs" / str(run_id) / "llm" / str(identifier)
            if directory.resolve() != directory or not directory.is_dir():
                continue
            entries = list(directory.iterdir())
            if any(entry.name not in allowed or entry.resolve() != entry or not entry.is_file() for entry in entries):
                continue
            for entry in entries:
                entry.unlink()
            directory.rmdir()
            layer.cache.delete("invocation", identifier)
            count += 1
            removed_in_batch += 1
        offset += len(batch) - removed_in_batch
    return count


def chart_specs(rows):
    def spec(title, x, y, series):
        return {"title": title, "x_label": x, "y_label": y, "series": series, "kind": "bar"}

    def counts(field, include=lambda _: True):
        values = Counter(str(row[field]) for row in rows if row.get(field) is not None and include(row))
        return [trace("Invocations", list(values), list(values.values()))] if values else []

    def per_model(field, divisor=1):
        choices = {}
        for row in rows:
            if row.get("model") and row.get(field) is not None:
                choices.setdefault(row["model"], []).append(row[field] / divisor)
        names = list(choices)
        return [trace(field, names, [sum(choices[name]) / len(choices[name]) for name in names])] if names else []

    return {
        "invocation_distribution": spec("Model invocation distribution", "Approved model", "Invocations", counts("model")),
        "inference_duration": spec("Mean measured request duration", "Approved model", "Seconds", per_model("duration_seconds")),
        "token_usage": spec("Mean reported token usage", "Approved model", "Tokens", per_model("prompt_eval_count") + per_model("eval_count")),
        "validation_outcomes": spec("Structured output validation outcomes", "Status", "Invocations",
                                    counts("outcome", lambda row: row.get("eval_count") is not None)),
        "model_loading_duration": spec("Mean Ollama model loading duration", "Approved model", "Seconds", per_model("load_duration", 1e9)),
        "tool_invocations": spec("Local deterministic tools", "Registered tool", "Invocations", counts("tool")),
        "memory_usage": spec("Measured process memory after inference", "Approved model", "MiB RSS", per_model("rss_bytes", 1024**2)),
        "request_outcomes": spec("Local request outcomes", "Recorded status", "Invocations", counts("outcome")),
    }


def report(layer, inventory):
    root = layer.workspace / "llm"
    rows = records(layer)
    graph = render(root, chart_specs(rows), "llm-trace-v1")
    output = root / "reports"
    if output.resolve() != output:
        raise ValueError("Unsafe LLM report directory.")
    output.mkdir(exist_ok=True)
    details = []
    for row in rows[:30]:
        directory = layer.workspace / "runs" / row["run_id"] / "llm" / row["invocation_id"]
        data = {file.stem: read_json(file) for file in directory.glob("*.json") if file.resolve() == file}
        details.append({"statistics": row, "evidence": data})
    encoded = json.dumps(details, ensure_ascii=False).replace("<", "\\u003c")
    gallery = []
    for name, item in graph.items():
        label = escape(name.replace("_", " ").title())
        if item["status"] == "generated":
            raw = base64.b64encode((root / item["png"]).read_bytes()).decode("ascii")
            gallery.append(f'<figure><img src="data:image/png;base64,{raw}" alt="{label}"><figcaption>{label}</figcaption></figure>')
        else:
            gallery.append(f"<p>{label} · No measurements available</p>")
    content = """<!doctype html><html lang="en"><meta charset="utf-8"><title>ADAML Local LLM Inspector</title>
<style>body{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;background:#edf3f8;color:#183349}section{background:white;border:1px solid #d3dfeb;border-radius:12px;margin:1rem 0;padding:1rem}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f6fa;padding:1rem}img{width:100%;height:auto}select{max-width:100%}</style>
<h1>Local LLM Integration Report</h1>
<section><h2>Installed models and roles</h2><p>ADAML keeps model calls local. It uses Qwen for small structured decisions, Qwen Coder for single-file ML code, and Nomic for semantic evidence. A single inference gate and zero keep-alive control generative resources.</p>"""
    content += "<pre>" + escape(json.dumps(inventory, ensure_ascii=False, indent=2)) + "</pre></section>"
    content += """<section><h2>Routing, prompts and results</h2><p>Select an invocation to inspect its versioned template, sanitized context, schema, validation and measured result. Structured outputs remain buffered until validated. Code checks are static.</p><label>Invocation <select id="choice"></select></label><pre id="trace"></pre></section>
<section><h2>Performance</h2>""" + "".join(gallery) + """</section>
<section><h2>Limits and tools</h2><p>Small models can omit fields or make mistakes. Bounded repair tries again. Metric values are provided separately as deterministic evidence. Managed operations use fixed tool schemas, with independent one-use approval for selected side effects. Conversation records stay local.</p></section>"""
    content += '<script id="rows" type="application/json">' + encoded + """</script>
<script>
const rows=JSON.parse(document.getElementById('rows').textContent), choice=document.getElementById('choice');
rows.forEach((row,i)=>{const option=document.createElement('option');option.value=i;
option.textContent=(row.statistics.model||row.statistics.tool||'Local action')+' · '+row.statistics.outcome+' · '+row.statistics.invocation_id;choice.append(option);});
function show(){document.getElementById('trace').textContent=JSON.stringify(rows[Number(choice.value)]??{},null,2);}
choice.addEventListener('change',show);show();
</script></html>"""
    destination = output / "Local_LLM_Integration_Report.html"
    destination.write_text(content, encoding="utf-8")
    return destination


async def create_report(settings, prune=False):
    layer = LocalLLM(settings.workspace_path, settings.ollama_host, settings.ollama_timeout_seconds,
                     trace_days=settings.llm_trace_days)
    try:
        if prune:
            await asyncio.to_thread(prune_expired, layer)
        try:
            inventory = await layer.inventory()
        except LLMError as error:
            inventory = {"available": False, "message": str(error)}
        return await asyncio.to_thread(report, layer, inventory)
    finally:
        await layer.close()
