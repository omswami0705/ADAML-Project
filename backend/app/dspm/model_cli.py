"""Operate the trained DSPM registry, experimental workflow and faculty demo from the CLI."""
import argparse
import asyncio
import json
from pathlib import Path
from uuid import UUID

from .model_data import DataError, load
from .model_ranking import RankingRequest, rank
from .model_registry import activate, model_directory, versions
from .model_report import graphs, report
from .model_training import TrainingOptions, run
from .workflow import managed_root, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("readiness", "train", "models", "activate", "evaluate", "rank", "graphs", "report", "demo"))
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    parser.add_argument("--mode", choices=("reviewed", "imported-proxy", "rule-proxy"), default="reviewed")
    parser.add_argument("--optimize", action="store_true")
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--model-id", type=UUID)
    parser.add_argument("--prediction-run", type=UUID)
    parser.add_argument("--requirements", type=Path)
    parser.add_argument("--allow-experimental", action="store_true")
    parser.add_argument("--cached-only", action="store_true")
    args = parser.parse_args()
    root = managed_root(args.workspace)
    cmd = args.command
    if cmd in {"activate", "evaluate", "graphs"} and args.model_id is None:
        parser.error("Provide --model-id.")
    if args.allow_experimental and not args.model_id:
        parser.error("Experimental inference requires an explicit --model-id.")
    try:
        if cmd == "readiness":
            _, result = load(root, args.mode)
        elif cmd == "train":
            result = run(root, TrainingOptions(mode=args.mode, optimize=args.optimize, trials=args.trials))
        elif cmd == "models":
            result = versions(root)
        elif cmd == "activate":
            activate(root, args.model_id)
            result = {"active": str(args.model_id)}
        elif cmd == "evaluate":
            result = read_json(model_directory(root, args.model_id) / "evaluation.json")
        elif cmd == "graphs":
            location, manifest = graphs(root, args.model_id, args.prediction_run)
            result = {"charts": str(location), "manifest": manifest}
        elif cmd == "report":
            result = {"report": str(report(root, args.model_id, args.prediction_run))}
        else:
            request = json.loads(args.requirements.read_text(encoding="utf-8-sig")) if args.requirements else {
                "problem_statement": "Predict whether a telecom customer will discontinue their subscription",
                "domain": "telecom", "target": "churn", "problem_type": "binary_classification",
                "expected_features": ["tenure", "monthly charges", "contract type"],
            }
            request.update(model_id=str(args.model_id) if args.model_id else None,
                           allow_experimental=args.allow_experimental, cached_only=args.cached_only)
            ranking = asyncio.run(rank(root, RankingRequest.model_validate(request)))
            result = {"run_id": ranking["run_id"], "method": ranking["method"], "providers": ranking["providers"],
                      "ranked": [{key: row[key] for key in ("dataset_id", "source", "prediction")} for row in ranking["ranking"]]}
            if cmd == "demo":
                model = ranking["model"]
                result["report"] = str(report(root, model["model_id"] if model else None, ranking["run_id"]))
        print(json.dumps(result, default=str, ensure_ascii=True, indent=2))
    except (DataError, OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
