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
from backend.app.ml_engine.evaluation import classify, cluster, regress
from backend.app.ml_engine.models import registry
from backend.app.schemas.project import ProblemType

ROOT = Path(__file__).resolve().parent


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def load_model(frame):
    metadata = read("models/model_metadata.json")
    artifact = ROOT / "models/best_model.joblib"
    expected = list(metadata["input_features"])
    if frame.empty or not set(expected).issubset(frame.columns):
        raise ValueError("Supply at least one row and every feature named in model_metadata.json.")
    if not metadata.get("sha256") or not artifact.is_file():
        raise ValueError("This export has no fitted prediction pipeline.")
    return metadata, load_verified(artifact, metadata["sha256"]), frame[expected]


def load_verified(path, expected_hash):
    with path.open("rb") as handle:
        if sha256(handle.read()).hexdigest() != expected_hash:
            raise ValueError("Model integrity check failed.")
        handle.seek(0)
        return joblib.load(handle)


def predict(frame):
    _, model, features = load_model(frame)
    return model.predict(features).tolist()


def evaluate(frame):
    metadata = read("models/model_metadata.json")
    if metadata.get("cluster_preprocessor_sha256"):
        transformation = load_verified(ROOT / "models/cluster_preprocessor.joblib", metadata["cluster_preprocessor_sha256"])
        values = transformation.transform(frame[list(metadata["input_features"])])
        parameters = metadata["hyperparameters"]
        estimator = registry(ProblemType.CLUSTERING)[metadata["algorithm"]].create(
            metadata["seed"], parameters.get("n_clusters", 3), parameters)
        return cluster(values, estimator.fit_predict(values), metadata["seed"])
    metadata, model, features = load_model(frame)
    task = metadata["problem_type"]
    predicted = model.predict(features)
    if task == ProblemType.CLUSTERING:
        return cluster(model[:-1].transform(features), predicted, metadata["seed"])
    target = frame[metadata["target"]]
    if task == ProblemType.REGRESSION:
        return regress(target.to_numpy(), predicted)[0]
    encoder = model.label_encoder_
    probabilities = model.predict_proba(features) if hasattr(model, "predict_proba") else None
    return classify(encoder.transform(target), encoder.transform(predicted), probabilities, encoder.classes_)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["predict", "evaluate", "train"])
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.operation == "evaluate":
        result = (evaluate(pd.read_csv(args.csv)) if args.csv
                  else read("models/model_metadata.json")["evaluation"])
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
