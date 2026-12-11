"""Diagnose workflow failures and plan bounded, versioned LangGraph reprocessing."""
from ..agents.base import AgentName

OWNED = {
    "requirements": ("requirements",),
    "resource_analysis": ("resources",),
    "dataset": ("dataset", "dataset_candidates"),
    "data_engineering": ("preprocessing", "profile"),
    "model_selection": ("models",),
    "training": ("training_id", "training_issue", "training_failure"),
    "evaluation": ("evaluation", "selected_model"),
    "development": ("development", "development_issue"),
}

RESPONSIBLE = {
    "requirements": AgentName.REQUIREMENTS,
    "resources": AgentName.RESOURCES,
    "dataset": AgentName.DATASET,
    "missing_values": AgentName.ENGINEERING,
    "encoding": AgentName.ENGINEERING,
    "scaling": AgentName.ENGINEERING,
    "partition_leakage": AgentName.ENGINEERING,
    "estimator": AgentName.SELECTION,
    "parameters": AgentName.TRAINING,
    "serialization": AgentName.TRAINING,
    "overfitting": AgentName.SELECTION,
    "evaluation": AgentName.EVALUATION,
    "generated_code": AgentName.DEVELOPMENT,
    "dependencies": AgentName.DEVELOPMENT,
    "prediction_schema": AgentName.DEVELOPMENT,
}

MAX_CORRECTIONS = 2


def diagnose_worker(folder, message):
    """Use recorded worker evidence and only route faults with supported diagnoses."""
    import json

    def report(filename, default):
        path = folder / filename
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default

    validation = report("pipeline_validation.json", {})
    if validation.get("holdout_consumed"):
        return None
    checks = validation.get("checks", [])
    if any(item.get("id") == "partition_overlap" and item.get("status") == "FAIL" for item in checks):
        return {"code": "partition_leakage", "error": message, "training_id": folder.name, "checks": checks}
    candidates = report("model_comparison.json", [])
    candidate_evidence = [{key: candidate.get(key) for key in ("model", "score", "status", "checks")}
                          for candidate in candidates]
    detail = " ".join(str(row.get("failure") or "") for row in candidates)
    evidence = f"{message} {detail}".casefold()
    signatures = {
        "resources": ("memoryerror", "deadline", "timed out", "memory limit", "memory budget"),
        "requirements": ("class count does not match the task", "regression requires a nonconstant numeric target"),
        "dataset": ("target contains missing", "target contains infinite", "target or sample leakage", "missing target column"),
        "partition_leakage": ("overlapping partition", "contain overlapping"),
        "missing_values": ("missing values", "contains nan"),
        "encoding": ("categorical", "ordinal"),
        "scaling": ("scal", "nonfinite", "non-finite"),
        "serialization": ("serialization or reload",),
        "overfitting": ("severe overfitting",),
        "parameters": ("invalidparametererror", "invalid hyperparameter", "unsupported parameter or value"),
        "estimator": ("incompatible estimator", "unsupported estimator", "model is unsupported"),
    }
    for code, phrases in signatures.items():
        if any(phrase in evidence for phrase in phrases):
            return {"code": code, "error": message, "candidate_failures": detail,
                    "training_id": folder.name, "checks": validation.get("checks", []),
                    "candidates": candidate_evidence}
    return None


def plan(state, issue, execution_id):
    """Archive active outputs before executing the responsible stage again."""
    history = list(state.data.get("correction_history", []))
    owner = RESPONSIBLE.get(issue["code"])
    if owner is None or len(history) >= MAX_CORRECTIONS or any(row["issue"]["code"] == issue["code"] for row in history):
        return None
    stages = list(OWNED)[list(OWNED).index(owner.value):]
    if owner == AgentName.RESOURCES:
        stages = [stage for stage in stages if stage not in {"dataset", "data_engineering"}]
    if history and history[-1]["status"] == "running":
        history[-1]["status"] = "superseded"
    artifact_owners = state.data.get("_observability_sources", {})
    previous = {key: state.data.pop(key) for stage in stages for key in OWNED[stage] if key in state.data}
    invalidated = {key: artifact_owners.pop(key)["artifact"] for key in previous if key in artifact_owners}
    step = {"iteration": len(history) + 1, "detected_by": "evaluation", "detector_execution_id": execution_id,
            "responsible_agent": owner.value, "issue": issue, "before": previous,
            "invalidated_artifacts": invalidated, "planned_stages": stages, "executions": [], "status": "running"}
    state.data["correction_history"] = [*history, step]
    state.next_node = owner.value
    return step


def active(state):
    """Return the current correction without changing historical runs."""
    history = state.data.get("correction_history", [])
    return history[-1] if history and history[-1]["status"] == "running" else None
