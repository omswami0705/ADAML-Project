"""Store and explicitly activate verified local DSPM artifacts with version-safe loading."""
from pathlib import Path
from uuid import UUID

import joblib

from ..ml_engine.engine import write_json
from .model_data import COLUMNS, DataError
from .preparation import digest
from .schemas import VERSION
from .workflow import read_json


def directory(root, name, create=False):
    root = root.resolve()
    path = root / name
    if path.resolve() != path:
        raise DataError("Unsafe DSPM artifact directory.")
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def model_directory(root, model_id):
    return directory(directory(root, "models"), str(UUID(str(model_id))))


def metadata(root, model_id):
    path = model_directory(root, model_id) / "model_metadata.json"
    if path.resolve() != path or not path.is_file():
        raise DataError("Model version was not found.")
    return read_json(path)


def versions(root):
    result = []
    for path in directory(root, "models").glob("*/model_metadata.json"):
        try:
            result.append(metadata(root, path.parent.name))
        except (ValueError, OSError):
            continue
    return sorted(result, key=lambda row: row["created_at"], reverse=True)


def activate(root, model_id):
    model = metadata(root, model_id)
    if model["feature_schema_version"] != VERSION or model["readiness"] != "reviewed_evaluation":
        raise DataError("Only a compatible model with reviewed evaluation may be activated.")
    write_json(directory(root, "models") / "active.json", {"model_id": str(model_id)})


def load_model(root, model_id=None, allow_experimental=False):
    if model_id is None:
        active = directory(root, "models") / "active.json"
        if active.resolve() != active or not active.is_file():
            raise DataError("No active DSPM model is available.")
        model_id = read_json(active)["model_id"]
    record = metadata(root, model_id)
    if record["feature_schema_version"] != VERSION or tuple(record["input_columns"]) != COLUMNS:
        raise DataError("Model feature schema is incompatible.")
    if record["readiness"] != "reviewed_evaluation" and not allow_experimental:
        raise DataError("Experimental models require explicit opt-in and model ID.")
    path = model_directory(root, model_id) / "best_model.joblib"
    if path.resolve() != path or not path.is_file() or digest(path) != record["sha256"]:
        raise DataError("Managed local model failed its integrity check.")
    return joblib.load(path), record
