"""Execute matched ADAML graph runs for three selection and correction policies."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from unittest.mock import patch
from time import monotonic, sleep

from fastapi.testclient import TestClient

from backend.app.agents.workflow_agents import AgentResult
from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.app.ml_engine.engine import inspect
from backend.app.schemas.project import ProblemType
from backend.tests.test_ml_engine import dataset
from backend.tests.test_workflows import respond


POLICIES = {"a": "performance", "b": "validation", "c": "correction"}
SEEDS = [42, 1729]
INITIAL_MODELS = {
    ProblemType.BINARY: ["logistic_regression", "decision_tree_classifier"],
    ProblemType.MULTICLASS: ["logistic_regression", "decision_tree_classifier"],
    ProblemType.REGRESSION: ["ridge", "decision_tree_regressor"],
    ProblemType.CLUSTERING: ["kmeans", "minibatch_kmeans"],
}


def write(root, name, payload):
    (root / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def status(client, run):
    deadline = monotonic() + 100
    while monotonic() < deadline:
        value = client.get(f"/api/workflows/{run}").json()
        if value["status"] != "running":
            return value["status"]
        sleep(.1)
    raise TimeoutError(f"Workflow exceeded the experiment timeout: {run}")


def experiment(client, workspace, csv, task, system, seed, fault=None, target="target"):
    app = client.app
    agents = app.state.workflows.agents
    agents.evaluation_policy = POLICIES[system]
    agents.seed = seed
    reply = client.post("/api/datasets/upload", params={"filename": csv.name}, content=csv.read_bytes(),
                        headers={"Content-Type": "text/csv"})
    reply.raise_for_status()
    started = monotonic()
    start = client.post("/api/workflows/start", json={"prompt": f"Evaluate {csv.stem} as {task.value}",
                        "problem_type": task.value, "target": None if task == ProblemType.CLUSTERING else target,
                        "dataset_id": reply.json()["id"], "use_llm": False})
    start.raise_for_status()
    run = start.json()["run_id"]
    assert status(client, run) == "waiting_for_user"
    respond(client, run, "preprocessing", **({"preprocessing": fault} if fault else {}))
    assert status(client, run) == "waiting_for_user"
    respond(client, run, "training")
    outcome = status(client, run)
    duration = monotonic() - started
    state = client.get(f"/api/workflows/{run}/state").json()
    data = state["data"]
    correction = data.get("correction_history", [])
    issue = data.get("training_issue") or (correction[0]["issue"] if correction else None)
    training_id = data.get("training_id")
    evidence_id = training_id or (issue or {}).get("training_id")
    evidence = workspace / "runs" / (evidence_id or "unavailable")
    verification = None
    if outcome == "completed":
        exported = client.post(f"/api/workflows/{run}/exports", json={})
        verification = exported.json().get("standalone_verification") if exported.is_success else {
            "status": "failed", "error": exported.json(),
        }
    return {
        "system": system, "case": csv.stem, "task": task, "seed": seed,
        "dataset_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(), "fault": fault,
        "workflow_id": run, "training_id": training_id, "status": outcome, "issue": issue,
        "error": state.get("error"), "workflow_seconds": duration, "corrections": correction,
        "candidates": read(evidence / "model_comparison.json"),
        "training": read(evidence / "training_report.json"),
        "resources": read(evidence / "resource_measurements.json"),
        "validation": read(evidence / "pipeline_validation.json"),
        "partitions": read(evidence / "pipeline_split.json"), "standalone": verification,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--churn-csv", type=Path, help="Existing telecom demonstration dataset")
    parser.add_argument("--churn-target", default="class")
    parser.add_argument("--case", help="Rerun one case and replace its rows in the previous study")
    parser.add_argument("--report", type=Path, default=Path("workspace/reports/epeof/continuation"))
    arguments = parser.parse_args()
    workspace = arguments.workspace.resolve()
    root = arguments.report.resolve()
    root.mkdir(parents=True, exist_ok=True)
    fixtures = workspace / "experiment_inputs"
    fixtures.mkdir(parents=True, exist_ok=True)
    cases = []
    for task in ProblemType:
        csv = fixtures / f"{task.value}.csv"
        frame = dataset(csv, task)
        cases.append((csv, task, None, "target"))
        if task == ProblemType.BINARY:
            imbalanced = fixtures / "imbalanced_binary.csv"
            frame.drop(frame[frame["target"] == "class-0"].index[24:]).to_csv(imbalanced, index=False)
            cases.append((imbalanced, task, None, "target"))
        if task == ProblemType.MULTICLASS:
            controlled = fixtures / "controlled_invalid_numeric_ordinal.csv"
            controlled.write_bytes(csv.read_bytes())
            cases.append((controlled, task, {"ordinal_categories": {frame.columns[0]: ["low", "high"]}}, "target"))
    if arguments.churn_csv:
        churn = fixtures / "telecom_churn.csv"
        churn.write_bytes(arguments.churn_csv.read_bytes())
        cases.append((churn, ProblemType.BINARY, None, arguments.churn_target))
    cases = [case for case in cases if not arguments.case or case[0].stem == arguments.case]
    if not cases:
        raise ValueError("Requested comparison case is unavailable.")
    protocol = {
        "systems": POLICIES, "seeds": SEEDS, "hardware_platform": platform.platform(),
        "dataset_sources": ["scikit-learn breast cancer, Iris, diabetes, seeded make_blobs"],
        "controlled_fault": "Apply an ordinal string order to a numeric Iris feature",
        "ordinary_runs": "Matching CSV, seed, initial settings and resource limits in each arm",
        "telecom_churn_included": bool(arguments.churn_csv), "execution_workspace": str(workspace),
        "initial_models": INITIAL_MODELS,
    }
    previous = root / "comparative_experiment_results.json"
    if arguments.case and previous.is_file():
        results = [row for row in read(previous) if row["case"] != arguments.case]
        original_protocol = read(root / "comparative_experiment_protocol.json")
        original_protocol.setdefault("reruns_with_fixed_initial_models", {})[arguments.case] = INITIAL_MODELS[cases[0][1]]
        protocol = original_protocol
    else:
        results = []
    write(root, "comparative_experiment_protocol", protocol)
    with TestClient(create_app(Settings(workspace=workspace)), base_url="http://127.0.0.1") as client:
        agents = client.app.state.workflows.agents
        normal_selection = agents.model_selection

        async def fixed_selection(state):
            if state.data.get("correction_history"):
                return await normal_selection(state)
            request = agents.ml_request(state)
            request = request.model_copy(update={"models": INITIAL_MODELS[request.problem_type]})
            models = inspect(request, "recommend", workspace)
            return AgentResult(updates={"models": models})

        with patch.object(agents, "model_selection", fixed_selection):
            for csv, task, fault, target in cases:
                for seed in SEEDS:
                    for system in POLICIES:
                        row = experiment(client, workspace, csv, task, system, seed, fault, target)
                        row["execution_workspace"] = str(workspace)
                        results.append(row)
                        write(root, "comparative_experiment_results", results)
                        print(csv.stem, seed, system, row["status"], flush=True)
    for system in POLICIES:
        write(root, f"system_{system}_results", [row for row in results if row["system"] == system])


if __name__ == "__main__":
    main()
