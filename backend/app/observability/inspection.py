"""Resolve run-isolated artifact lineage and build read-only inspection views from observed evidence."""
import asyncio
import json
from collections import Counter
from pathlib import PurePosixPath
from time import perf_counter
from uuid import NAMESPACE_URL, UUID, uuid5

from ..agents.base import AgentName
from ..ml_engine.jobs import run_directory
from .store import public

TRAINING = {"pipeline_validation.json", "pipeline_acceptance.json", "pipeline_split.json", "dataset_profile.json", "preprocessing_report.json", "feature_report.json", "training_report.json",
            "model_recommendations.json", "model_comparison.json", "evaluation_report.json", "visualizations.json",
            "model_metadata.json", "results.json", "resource_measurements.json"}
INSPECTABLE = {"input.json", "output.json", "execution.json", "execution_plan.json", "execution_statistics.json",
               "validation_report.json", "tool_calls.json", "candidate_evidence.json", "dataset_profile.json",
               "preprocessing_plan.json", "project_specification.json", "generated_code_manifest.json"}


def read_evidence(path, cap=2 * 1024**2):
    if path.resolve() != path or not path.is_file() or path.stat().st_size > cap:
        return None
    return public(json.loads(path.read_text(encoding="utf-8")))


def registry(workspace, run_id, rows, training_id=None):
    folder = run_directory(workspace, run_id)
    values = {}
    consumers = {}
    for row in rows:
        if row["event_type"] == "workflow.communication.recorded":
            handoff = row["payload"]
            consumers.setdefault(handoff["artifact"], []).append({"agent": handoff["receiver"], "field": handoff["field"],
                                                           "execution_id": row["execution_id"], "event_id": row["event_id"]})
        if row["event_type"] == "workflow.artifact.registered":
            relative = row["payload"]["artifact"]
            parts = PurePosixPath(relative).parts
            if len(parts) != 4 or parts[0] not in {agent.value for agent in AgentName} or parts[1] != "executions" or parts[-1] != "output.json":
                continue
            try:
                UUID(parts[2])
            except ValueError:
                continue
            path = folder.joinpath(*parts)
            if path.resolve() == path and path.is_file():
                values[relative] = {"producer": row["agent_id"], "execution_id": row["execution_id"], "fields": row["payload"]["fields"],
                                    "source": "agent_output", "bytes": path.stat().st_size, "origin_event_id": row["event_id"]}
    if training_id:
        training = run_directory(workspace, UUID(str(training_id)))
        for name in sorted(TRAINING):
            path = training / name
            if path.resolve() == path and path.is_file():
                reference = f"training-run/{training_id}/{name}"
                values[reference] = {"producer": ("evaluation" if name == "evaluation_report.json" else "training"),
                                     "source": "referenced_ml_run", "bytes": path.stat().st_size, "execution_id": None}
    for reference, info in values.items():
        info.update(id=str(uuid5(NAMESPACE_URL, f"{run_id}:{reference}")), reference=reference, consumers=consumers.get(reference, []))
    return list(values.values())


def graph(rows, artifacts):
    links = Counter((row["payload"]["sender"], row["payload"]["receiver"]) for row in rows
                    if row["event_type"] == "workflow.communication.recorded")
    communication = [{"source": source, "target": target, "count": count} for (source, target), count in sorted(links.items())]
    edges = []
    for item in artifacts:
        edges.append({"source": item["producer"], "target": item["id"], "kind": "produced"})
        edges.extend({"source": item["id"], "target": owner["agent"], "kind": "consumed", "field": owner["field"]}
                     for owner in item["consumers"])
    return communication, edges


async def snapshot(manager, store, run_id):
    state = await manager.state(run_id)
    return await asyncio.to_thread(build_snapshot, manager, store, run_id, state)


def build_snapshot(manager, store, run_id, state):
    started = perf_counter()
    rows = store.events(run_id, limit=5000)
    handoffs = [row for row in rows if row["event_type"] == "workflow.communication.recorded"]
    artifacts = registry(manager.workspace, run_id, rows, state.data.get("training_id"))
    links, lineage = graph(rows, artifacts)
    sections = {}
    folder = run_directory(manager.workspace, run_id)
    for agent in AgentName:
        root = folder / agent.value / "executions"
        attempts = []
        if root.resolve() == root and root.is_dir():
            for path in sorted(root.iterdir()):
                if path.resolve() != path or not path.is_dir():
                    continue
                try:
                    identifier = str(UUID(path.name))
                except ValueError:
                    continue
                pieces = {name: data for name in ("input.json", "output.json", "execution_plan.json", "execution_statistics.json", "validation_report.json")
                          if (data := read_evidence(path / name)) is not None}
                attempts.append({"execution_id": identifier, "evidence": pieces})
        sections[agent.value] = attempts
    metrics = {}
    training_job = None
    if "training" in state.agents:
        training_id = state.data.get("training_id") or (state.data.get("training_failure") or {}).get("training_id")
        history = state.data.get("correction_history", [])
        namespace = f"{run_id}:training:{state.retries}"
        if history:
            namespace += f":correction:{history[-1]['iteration']}"
        worker_id = UUID(training_id) if training_id else uuid5(NAMESPACE_URL, namespace)
        worker_folder = run_directory(manager.workspace, worker_id)
        training_job = read_evidence(worker_folder / "status.json")
    training_id = state.data.get("training_id")
    if not training_id and training_job and training_job.get("status") == "failed":
        training_id = str(worker_id)
    if training_id:
        training = run_directory(manager.workspace, UUID(training_id))
        metrics = {name: data for name in sorted(TRAINING) if (data := read_evidence(training / name)) is not None}
    llm = []
    root = folder / "llm"
    if root.resolve() == root and root.is_dir():
        for path in root.iterdir():
            if path.resolve() == path and path.is_dir():
                evidence = {name: data for name in ("model_selection.json", "prompt.json", "validation_report.json", "inference_statistics.json", "output.json")
                            if (data := read_evidence(path / name)) is not None}
                llm.append({"invocation_id": path.name, "evidence": evidence})
    experiment_path = manager.workspace / "reports/epeof/final-study/comparative_experiment_results.json"
    experiment = read_evidence(experiment_path)
    summaries = []
    if isinstance(experiment, list):
        for system in ("a", "b", "c"):
            attempts = [item for item in experiment if isinstance(item, dict) and item.get("system") == system]
            if attempts:
                summaries.append({"system": system.upper(), "total": len(attempts),
                                  "completed": sum(item.get("status") == "completed" for item in attempts),
                                  "controlled_total": sum(bool(item.get("fault")) for item in attempts),
                                  "controlled_completed": sum(bool(item.get("fault")) and item.get("status") == "completed"
                                                              for item in attempts)})
    return {
        "experiments": summaries,
        "overview": {**manager.status(run_id), "prompt": public(state.input.prompt), "agent_count": len(sections)},
        "agents": sections, "communications": handoffs, "communication_graph": links, "data_flow": lineage,
        "artifacts": artifacts, "state": public(state.model_dump(mode="json")),
        "state_history": [row for row in rows if row["event_type"] == "workflow.state.changed"],
        "decisions": [row for row in rows if row["event_type"] in {"workflow.route", "workflow.interaction.answered"}],
        "tools": [row for row in rows if row["event_type"].startswith("workflow.tool.")],
        "llm_invocations": llm, "timeline": rows, "dspm": read_evidence(folder / "dataset/candidate_evidence.json"),
        "training_job": training_job,
        "training": metrics,
        "statistics": {"indexed_events": store.count(run_id), "visible_events": len(rows),
                       "communications": len(handoffs), "artifacts": len(artifacts),
                       "execution_count": sum(map(len, sections.values())), "event_database_bytes": store.path.stat().st_size,
                       "source_log_bytes": (folder / "events.jsonl").stat().st_size if (folder / "events.jsonl").is_file() else 0,
                       "inspection_read_seconds": perf_counter() - started},
    }


def replay(rows, after=0, limit=100):
    """Return recorded frames without executing tools, models or graph nodes."""
    selected = [row for row in rows if row["sequence_number"] > after][:limit]
    return {"frames": selected, "next_sequence": selected[-1]["sequence_number"] if selected else after,
            "mode": "observation_only"}
