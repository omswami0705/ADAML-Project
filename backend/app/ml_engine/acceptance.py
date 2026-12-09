"""Compile frozen acceptance constraints and report executable pipeline checks."""
import re
from datetime import datetime, timezone


def from_prompt(prompt):
    pattern = (r"\b(accuracy|balanced accuracy|macro f1|f1(?:[- ]score)?|minority(?:[- ]class)? recall|"
               r"roc[- ]auc|mae|rmse|r²|r2|silhouette)\s*(?:of\s+)?"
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
