"""Run prediction, view the recorded evaluation, or retrain a standalone ADAML export."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from uuid import uuid4

import joblib
import pandas as pd
from backend.app.ml_engine.config import Request
from backend.app.ml_engine.engine import run

ROOT = Path(__file__).resolve().parent


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def predict(frame):
    metadata = read("models/model_metadata.json")
    artifact = ROOT / "models/best_model.joblib"
    expected = list(metadata["input_features"])
    if frame.empty or not set(expected).issubset(frame.columns):
        raise ValueError("Supply at least one row and every feature named in model_metadata.json.")
    if not metadata.get("sha256") or not artifact.is_file():
        raise ValueError("This export has no fitted prediction pipeline.")
    with artifact.open("rb") as handle:
        if sha256(handle.read()).hexdigest() != metadata["sha256"]:
            raise ValueError("Model integrity check failed.")
        handle.seek(0)
        model = joblib.load(handle)
    values = model.predict(frame[expected])
    return values.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["predict", "evaluate", "train"])
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.operation == "evaluate":
        result = read("models/model_metadata.json")["evaluation"]
    elif args.operation == "predict":
        if args.csv is None:
            parser.error("predict requires --csv")
        result = predict(pd.read_csv(args.csv))
    else:
        options = read("project_config.json")
        dataset = args.csv or ROOT / options["dataset"]
        if not dataset.is_file():
            parser.error("Supply the original or a compatible CSV with --csv")
        options["dataset"] = dataset.resolve()
        result = run(Request.model_validate(options), ROOT / "retraining", uuid4())
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
