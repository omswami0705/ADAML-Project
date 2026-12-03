"""Verify Phase 4 manifests and provide leakage-aware DSPM training and preprocessing inputs."""
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer

from ..dataset_engine.discovery import FEATURES
from .features import validate_vector
from .preparation import digest, separated
from .schemas import VERSION
from .workflow import read_json, read_jsonl

COLUMNS = (*FEATURES, *("missing_" + name for name in FEATURES))
TARGET = "suitability_score"
PARTITIONS = ("train", "validation", "test")


class DataError(ValueError):
    """Signal invalid corpus evidence or insufficient eligible labels."""


def load(root, mode="reviewed"):
    processed = root / "processed"
    paths = {
        "master": "dspm_master_dataset.csv", "features": "feature_manifest.json", "version": "dataset_version.json",
        "split": "split_manifest.json", "quality": "dataset_quality_report.json",
    }
    for key, name in paths.items():
        path = processed / name
        if not path.is_file() or path.resolve() != path:
            raise DataError(f"Missing or unsafe Phase 4 {key} artifact.")
    version = read_json(processed / paths["version"])
    manifest = read_json(processed / paths["features"])
    split_manifest = read_json(processed / paths["split"])
    quality = read_json(processed / paths["quality"])
    if manifest["version"] != VERSION or tuple(manifest["model_input_columns"]) != COLUMNS or version["feature_schema_version"] != VERSION:
        raise DataError("The feature manifest does not match the approved DSPM input schema.")
    for key in ("master", "features", "split", "quality"):
        name = paths[key]
        if digest(processed / name) != version["sha256"].get(f"processed/{name}"):
            raise DataError(f"The Phase 4 {key} hash does not match its version manifest.")
    master = pd.read_csv(processed / paths["master"], keep_default_na=False, na_values=[""])
    required = {*COLUMNS, TARGET, "pair_id", "problem_id", "problem_family_id", "dataset_id",
                "label_source", "review_status", "split", "problem_type", "domain"}
    if not required <= set(master) or master[["pair_id", "problem_id", "problem_family_id", "dataset_id"]].isna().any().any():
        raise DataError("Master dataset omits required identifiers, labels or features.")
    if master.empty or master.pair_id.duplicated().any() or master.duplicated(["problem_id", "dataset_id"]).any():
        raise DataError("Master dataset is empty or contains duplicate pairs.")
    if master.groupby("problem_id").problem_family_id.nunique().max() != 1:
        raise DataError("A problem belongs to multiple families.")
    if not master.label_source.isin(["human", "provisional", "weak", "pending"]).all():
        raise DataError("Unknown annotation provenance.")
    statuses = {"human": "reviewed", "provisional": "provisional", "weak": "weak", "pending": "pending"}
    if not master.label_source.map(statuses).eq(master.review_status).all():
        raise DataError("Label source and review status disagree.")
    if not master.loc[master.label_source != "pending", TARGET].between(0, 100).all() or master.loc[master.label_source == "pending", TARGET].notna().any():
        raise DataError("Scores and label provenance disagree or fall outside 0–100.")
    for row in master[list(FEATURES)].to_dict("records"):
        validate_vector({key: None if pd.isna(value) else value for key, value in row.items()})
    for feature in FEATURES:
        if not master[f"missing_{feature}"].eq(master[feature].isna().astype(int)).all():
            raise DataError(f"Missingness indicator disagrees with {feature}.")

    for relative in ("processed/pair_evidence.jsonl", "raw/dataset_metadata.jsonl"):
        path = root / relative
        if not path.is_file() or path.resolve() != path or digest(path) != version["sha256"].get(relative):
            raise DataError("Phase 4 evidence no longer matches the version manifest.")
    evidence_rows = read_jsonl(processed / "pair_evidence.jsonl")
    evidence = {row["pair"]["pair_id"]: row for row in evidence_rows}
    if len(evidence_rows) != len(evidence) or set(master.pair_id) != set(evidence):
        raise DataError("Master pair IDs disagree with the calculation evidence.")
    catalog = {f"{row['metadata']['provider']}:{row['metadata']['dataset_id']}": row["duplicate_group"]
               for row in read_jsonl(root / "raw/dataset_metadata.jsonl")}
    master["duplicate_group"] = master.dataset_id.map(catalog)
    master["baseline_score"] = master.pair_id.map(lambda key: evidence[key]["baseline"]["score"])
    report = {
        "dataset_version": version["version"], "feature_schema_version": VERSION, "master_rows": len(master),
        "families": int(master.problem_family_id.nunique()), "datasets": int(master.dataset_id.nunique()),
        "label_sources": dict(Counter(master.label_source)), "feature_missing": {name: int(master[name].isna().sum()) for name in FEATURES},
        "phase4_split": split_manifest, "quality_flags": {key: quality.get(key) for key in
            ("duplicate_problem_statements", "possible_duplicate_dataset_groups", "potential_target_leakage_correlations")},
        "mode": mode, "status": "blocked", "reason": None,
    }
    if quality.get("duplicate_problem_statements") or quality.get("duplicate_pairs") or quality.get("duplicate_catalog_ids"):
        raise DataError("Phase 4 reports duplicate statements, catalog records or pairs.")
    if mode == "reviewed":
        if split_manifest["status"] != "complete":
            report["reason"] = "Independently reviewed Phase 4 partitions are incomplete."
            return {}, report
        parts = {}
        by_pair = master.set_index("pair_id", drop=False)
        for name in (*PARTITIONS, "dataset_disjoint_test"):
            filename = f"dspm_{name}.csv"
            path = processed / filename
            if name == "dataset_disjoint_test" and not path.exists():
                continue
            if not path.is_file() or path.resolve() != path or digest(path) != version["sha256"].get(f"processed/{filename}"):
                raise DataError(f"Missing or altered Phase 4 {name} partition.")
            ids = pd.read_csv(path, usecols=["pair_id"]).pair_id.tolist()
            parts[name] = by_pair.loc[ids].reset_index(drop=True)
            expected = "test" if name == "dataset_disjoint_test" else name
            if not parts[name].split.eq(expected).all() or not parts[name].label_source.eq("human").all():
                raise DataError("Reviewed partitions contain incorrect split assignments or label provenance.")
    else:
        proxy = master.copy()
        if mode == "rule-proxy":
            proxy = proxy[proxy.baseline_score.notna()].copy()
            proxy[TARGET] = proxy.baseline_score
            proxy["label_source"], proxy["review_status"] = "weak", "weak"
            report["experimental_target"] = "Phase 4 rule baseline score; no independent suitability evidence."
        else:
            proxy = proxy[proxy.label_source.isin(["provisional", "weak"]) & proxy[TARGET].notna()].copy()
            report["experimental_target"] = "Imported provisional or weak annotations."
        grouped, _, _ = separated(proxy.to_dict("records"), accepted_sources={"weak", "provisional"})
        if not grouped:
            report["reason"] = "Experimental grouped training needs at least 15 eligible rows across five families."
            return {}, report
        parts = {name: pd.DataFrame(rows) for name, rows in grouped.items()}
    report["partition_rows"] = {name: len(frame) for name, frame in parts.items()}
    report["training_label_sources"] = dict(Counter(parts["train"].label_source))
    report["leakage_checks"] = verify(parts)
    report.update(status="ready" if mode == "reviewed" else "experimental", independent_test=mode == "reviewed")
    return parts, report


def verify(parts):
    for name in PARTITIONS:
        rows = parts[name]
        if rows.empty or rows.pair_id.duplicated().any() or rows[TARGET].isna().any() or rows.label_source.eq("pending").any():
            raise DataError(f"{name} has no eligible rows or contains duplicates or pending labels.")
    for left, right in combinations(PARTITIONS, 2):
        for column in ("pair_id", "problem_id", "problem_family_id"):
            if set(parts[left][column]) & set(parts[right][column]):
                raise DataError(f"{column} crosses {left} and {right}.")
    if "dataset_disjoint_test" in parts:
        disjoint = parts["dataset_disjoint_test"]
        known = set(parts["train"].duplicate_group) | set(parts["validation"].duplicate_group)
        if disjoint.duplicate_group.isna().any() or known & set(disjoint.duplicate_group) or not set(disjoint.pair_id) <= set(parts["test"].pair_id):
            raise DataError("Dataset-disjoint partition overlaps known training or validation groups.")
    return {"family_overlap": False, "problem_overlap": False, "pair_overlap": False,
            "dataset_disjoint_checked": "dataset_disjoint_test" in parts}


class ModelInputs(TransformerMixin, BaseEstimator):
    """Fit median imputation within each training fold and preserve explicit indicators."""
    def __init__(self, log_sizes=True):
        self.log_sizes = log_sizes

    def numeric(self, frame):
        values = frame.loc[:, list(FEATURES)].astype(float).replace([np.inf, -np.inf], np.nan)
        if self.log_sizes:
            for name in ("dataset_size_mb", "row_count"):
                values[name] = np.log1p(values[name])
        return values

    def fit(self, frame, y=None):
        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(self.numeric(frame))
        return self

    def transform(self, frame):
        values = self.numeric(frame)
        missing = values.isna().to_numpy(dtype=float)
        task = frame["problem_type"] if "problem_type" in frame else pd.Series("", index=frame.index)
        not_applicable = np.column_stack([task.eq("clustering"), task.isin(["clustering", "regression"])])
        return np.column_stack([self.imputer_.transform(values), missing, not_applicable]).astype(np.float32)

    def get_feature_names_out(self, input_features=None):
        return np.asarray((*COLUMNS, "not_applicable_target_match", "not_applicable_class_balance_score"))
