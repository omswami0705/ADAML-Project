"""Compile frozen acceptance constraints and report executable pipeline checks."""
import re
from datetime import datetime, timezone

from ..schemas.project import ProblemType


def from_prompt(prompt):
    pattern = (r"\b(accuracy|balanced accuracy|macro f1|f1(?:[- ]score)?|minority(?:[- ]class)? recall|"
               r"roc[- ]auc|pr[- ]auc|mae|rmse|r²|r2|silhouette)\s*(?:of\s+)?"
               r"(at least|at most|>=|<=)\s*(\d+(?:\.\d+)?)(\s*%)?")
    constraints = []
    for found in re.finditer(pattern, prompt, re.I):
        label, operator, value, percent = found.groups()
        metric = label.lower().replace("-", "_").replace(" ", "_")
        metric = {"macro_f1": "f1_macro", "f1": "f1_macro", "f1_score": "f1_macro",
                  "r²": "r2", "minority_class_recall": "minority_recall"}.get(metric, metric)
        constraints.append({"metric": metric, "operator": "min" if operator in ("at least", ">=") else "max",
                            "value": float(value) / (100 if percent else 1)})
    return constraints


def requirement_policy(task, requirements):
    """Describe task-specific metrics and assumptions before candidate training."""
    task_metrics = {
        ProblemType.BINARY: ("macro_f1", ["balanced_accuracy", "minority_recall", "roc_auc", "pr_auc_average_precision"]),
        ProblemType.MULTICLASS: ("macro_f1", ["balanced_accuracy", "recall_macro", "roc_auc"]),
        ProblemType.REGRESSION: ("rmse", ["mae", "r2"]),
        ProblemType.CLUSTERING: ("silhouette", ["davies_bouldin", "calinski_harabasz", "cluster_sizes", "noise_percentage"]),
    }
    primary, secondary = task_metrics[task]
    return {
        "task": task, "problem_statement": requirements["problem_statement"],
        "target": requirements["target_column"], "requested_features": requirements.get("expected_features", []),
        "primary_metric": primary, "secondary_metrics": secondary, "thresholds": requirements["acceptance"],
        "assumptions": requirements.get("assumptions", []) + ["Use the task's primary metric to compare development candidates."],
        "validation_checks": ["target_exclusion", "partition_overlap", "finite_development_transforms", "final_holdout", "serialization"],
        "explicit_requirements": requirements.get("explicit_requirements", []),
        "preferred_metrics": requirements.get("preferred_metrics", []),
    }


def check(identifier, name, expected, actual, passed, *, agent="evaluation", action=None):
    return {"id": identifier, "name": name, "description": name, "severity": "blocking",
            "status": "NOT_APPLICABLE" if passed is None else "PASS" if passed else "FAIL",
            "applicable": passed is not None, "expected": expected, "actual": actual,
            "evidence": {"observed": actual}, "agent": agent, "corrective_action": action,
            "timestamp": datetime.now(timezone.utc).isoformat(), "artifacts": ["pipeline_validation.json"]}


def acceptance_checks(constraints, metrics):
    checks = []
    for index, constraint in enumerate(constraints):
        metric = constraint.metric
        actual = metrics.get(metric)
        passed = actual is not None and (
            actual >= constraint.value if constraint.operator == "min" else actual <= constraint.value)
        checks.append(check(f"acceptance_{index + 1}", metric, constraint.model_dump(), actual, passed,
                            action="Review the requirement or provide a new independent evaluation dataset."))
    return checks
