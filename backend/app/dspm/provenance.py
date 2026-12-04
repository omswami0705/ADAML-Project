"""Resolve DSPM provenance from its recorded training run and verified source corpus."""
import json
from collections import Counter

from .model_data import DataError, TARGET, load
from .model_registry import directory, metadata, model_directory
from .preparation import digest
from .workflow import read_json


def provenance(root, model_id):
    active = directory(root, "models") / "active.json"
    active_id = read_json(active).get("model_id") if active.is_file() and active.resolve() == active else None
    result = {"active_model_id": active_id, "selection": "explicit" if model_id else "registry default"}
    model_id = model_id or active_id
    if model_id is None:
        return {**result, "unavailable": "No reviewed model is activated. Select an explicit model to inspect."}
    record = metadata(root, model_id)
    folder = model_directory(root, model_id)
    trace = directory(directory(root, "training_runs"), record["run_id"])
    result.update(model=record)
    for key, path in {
        "configuration": folder / "training_configuration.json",
        "evaluation": folder / "evaluation.json",
        "comparison": folder / "model_comparison.json",
        "training_validation": trace / "dataset_validation.json",
    }.items():
        result[key] = read_json(path) if path.is_file() and path.resolve() == path else None
    fitted = folder / "best_model.joblib"
    result["artifact"] = {"path": fitted.relative_to(root).as_posix(),
                          "sha256_verified": fitted.is_file() and fitted.resolve() == fitted and digest(fitted) == record["sha256"]}
    mode = (result["configuration"] or {}).get("mode")
    try:
        if mode not in {"reviewed", "rule-proxy", "imported-proxy"}:
            raise DataError("The original training mode is unavailable.")
        partitions, validation = load(root, mode)
        train = partitions.get("train")
        if validation["dataset_version"] != record["dataset_version"] or train is None or len(train) != record["training_records"]:
            raise DataError("The current corpus cannot reproduce the recorded training partition.")
        features = [name for name in record["input_columns"] if name in train]
        labels = Counter(min(90, int(value // 10) * 10) for value in train[TARGET])
        result["training_data"] = {
            "source": "processed/dspm_master_dataset.csv",
            "source_sha256": digest(root / "processed/dspm_master_dataset.csv"),
            "partition": "reconstructed with the recorded deterministic splitter",
            "rows": len(train), "label_histogram": dict(sorted(labels.items())),
            "preview": json.loads(train[[*features, TARGET]].head(5).to_json(orient="records")),
            "feature_distribution": json.loads(train[features].describe().to_json()),
        }
    except (DataError, OSError, ValueError) as failure:
        result["training_data_unavailable"] = str(failure)
    return result
