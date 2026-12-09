"""Run a reproducible four-task EPEOF comparison and save measured evidence."""
import json
from pathlib import Path

from backend.app.ml_engine.config import Request
from backend.app.ml_engine.engine import run
from backend.app.schemas.project import ProblemType
from backend.tests.test_ml_engine import dataset


def main():
    root = Path("workspace/reports/epeof").resolve()
    root.mkdir(parents=True, exist_ok=True)
    results = []
    for task in ProblemType:
        if task.value not in {"binary_classification", "multiclass_classification", "regression", "clustering"}:
            continue
        path = root / f"{task.value}.csv"
        dataset(path, task)
        target = None if task == ProblemType.CLUSTERING else "target"
        result = run(Request(dataset=path, problem_type=task, target=target), root)
        artifacts = root / "runs" / result["run_id"]
        candidates = json.loads((artifacts / "model_comparison.json").read_text(encoding="utf-8"))
        eligible = [item for item in candidates if item.get("suitability") and item["status"] == "validated"]
        performance = min(eligible, key=lambda item: item["score"] if task == ProblemType.REGRESSION else -item["score"])
        results.append({"task": task.value, **result, "performance_only_on_same_candidates": performance["model"],
                        "candidates": candidates, "artifacts": str(artifacts)})
    (root / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for result in results:
        print(result["task"], result["selected_model"], result["performance_only_on_same_candidates"])


if __name__ == "__main__":
    main()
