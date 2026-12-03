"""Reuse the Phase 3 feature vector and expose auditable calculations and baseline evidence."""
import math

import psutil

from ..dataset_engine.discovery import FEATURES, assess, features, words
from ..ml_engine.config import Limits
from ..ml_engine.data import CLASSIFICATION
from ..schemas.project import ProblemType
from .embeddings import components, cosine, embedding_text
from .schemas import BASELINE_LABEL, VERSION

DEFINITIONS = (
    ("dot(a,b) / (norm(a) × norm(b))", ("description", "name", "feature_names"), -1, 1, "Parallel vectors give 1."),
    ("1 if the requested task appears in dataset task metadata, otherwise 0", ("supported_problem_types",), 0, 1, "Known binary support for a binary task gives 1."),
    ("1 if normalized target token sets are equal", ("target_column",), 0, 1, "Customer churn and customer_churn give 1."),
    ("matched requested tokens / requested tokens", ("feature_names",), 0, 1, "Three of four requested tokens gives 0.75."),
    ("1 if known domain token sets overlap", ("domain",), 0, 1, "Agriculture and precision agriculture give 1."),
    ("record count reported by the source", ("row_count",), 0, None, "A dataset with 150 records gives 150."),
    ("column count reported by the source", ("column_count",), 0, None, "Four features plus a target gives 5."),
    ("reported missing percentage / 100", ("missing_value_percentage",), 0, 1, "12 percent gives 0.12."),
    ("reported duplicate percentage / 100", ("duplicate_percentage",), 0, 1, "Five percent gives 0.05."),
    ("smallest class count / largest class count", ("class_distribution",), 0, 1, "10 and 40 examples give 0.25."),
    ("0 if a known size exceeds a limit; 1 if all three dimensions are known and within limits", ("row_count", "column_count", "file_size_bytes"), 0, 1, "A known row-count violation gives 0 even if file size is missing."),
    ("reported bytes / 1,048,576", ("file_size_bytes",), 0, None, "2,097,152 bytes gives 2 MiB."),
    ("count of known fields / 8", ("description", "license", "row_count", "column_count", "file_size_bytes", "target_column", "file_format", "download_available"), 0, 1, "Six available fields gives 0.75."),
    ("convert a known availability flag to 0 or 1", ("download_available",), 0, 1, "Known inaccessible gives 0."),
    ("1 if a license field is populated, otherwise 0", ("license",), 0, 1, "Unreported license gives 0 for presence."),
)
WEIGHTS = {"semantic_similarity": 2, "problem_type_match": 3, "target_match": 3,
           "feature_overlap": 2, "domain_match": 1, "hardware_compatibility": 2,
           "metadata_completeness": 1, "download_availability": 1, "license_availability": 1}


def schema():
    columns = []
    for name, (formula, fields, low, high, example) in zip(FEATURES, DEFINITIONS, strict=True):
        columns.append({"name": name, "type": "integer" if name in ("row_count", "column_count") else "number",
                        "min": low, "max": high, "formula": formula, "source_fields": fields, "example": example,
                        "missing": "null; see per-pair availability state",
                        "applicability": "classification" if name == "class_balance_score" else
                                         "supervised tasks" if name == "target_match" else "all tasks"})
    return {"version": VERSION, "columns": columns}


def calculate(problem, dataset, vectors, limits=None, technical=False, memory_bytes=None):
    limits = limits or Limits()
    meta, req = dataset.metadata, problem.requirements
    vector = features(meta, req, limits)
    values = dict(zip(vector.names, vector.values, strict=True))
    left = vectors.get(embedding_text(problem=problem))
    right = vectors.get(embedding_text(metadata=meta))
    if left and right and left["digest"] == right["digest"]:
        try:
            values["semantic_similarity"] = cosine(left["vector"], right["vector"])
        except ValueError:
            pass
    requested = set().union(*(words(feature) for feature in req.expected_features))
    available = set().union(*(words(feature) for feature in meta.feature_names))
    matched = sorted(requested & available)
    details = {
        "semantic_similarity": {"problem_text": embedding_text(problem=problem), "dataset_text": embedding_text(metadata=meta),
                                "normalization": "Divide the dot product by both vector lengths; no rescaling in the feature vector.",
                                "embeddings": [embedding_summary(row, technical) for row in (left, right)],
                                "component_embeddings": {
                                    side: {key: embedding_summary(vectors.get(text), technical) for key, text in items.items()}
                                    for side, items in (("problem", components(problem=problem)), ("dataset", components(metadata=meta)))
                                }},
        "problem_type_match": {"requested": req.problem_type, "supported": meta.supported_problem_types},
        "target_match": {"requested": req.target, "provided": meta.target_column,
                         "requested_tokens": sorted(words(req.target)), "provided_tokens": sorted(words(meta.target_column))},
        "feature_overlap": {"expected_features": req.expected_features, "available_features": meta.feature_names,
                            "matched_tokens": matched, "unmatched_tokens": sorted(requested - available),
                            "calculation": f"{len(matched)} / {len(requested)}" if requested and available else None},
        "domain_match": {"requested_domain": req.domain, "provided_domain": meta.domain},
        "hardware_compatibility": {
            "estimated_numeric_matrix_bytes": meta.row_count * meta.column_count * 8 if meta.row_count and meta.column_count else None,
            "available_memory_bytes": memory_bytes if memory_bytes is not None else psutil.virtual_memory().available,
            "estimated_memory_note": "The dense float64 estimate excludes preprocessing and is recorded for context.",
            "decision_limits": {"rows": limits.max_rows, "columns": limits.max_columns, "bytes": limits.max_file_mb * 1024**2},
        },
    }
    calculations = []
    for entry in schema()["columns"]:
        name = entry["name"]
        applicable = not (name == "target_match" and req.problem_type == ProblemType.CLUSTERING
                          or name == "class_balance_score" and req.problem_type not in CLASSIFICATION)
        if not applicable:
            values[name] = None
        value = values[name]
        calculations.append({
            **entry, "value": value, "availability": "available" if value is not None else "unavailable" if applicable else "not_applicable",
            "inputs": {**{field: getattr(meta, field) for field in entry["source_fields"]}, **details.get(name, {})},
            "provenance": ({"embedding_model": left["model"], "embedding_digest": left["digest"]}
                           if name == "semantic_similarity" and value is not None else
                           {field: dataset.evidence.get(field) for field in entry["source_fields"]}),
        })
    validate_vector(values)
    return values, calculations, assess(meta, req, limits).model_dump(mode="json")


def validate_vector(values):
    if tuple(values) != FEATURES:
        raise ValueError("DSPM features are missing or out of order.")
    for entry in schema()["columns"]:
        value = values[entry["name"]]
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value)
            or value < entry["min"] or (entry["max"] is not None and value > entry["max"])
            or (entry["type"] == "integer" and value != int(value))
        ):
            raise ValueError(f"Invalid feature value: {entry['name']}")


def embedding_summary(row, technical):
    if row is None:
        return None
    summary = {key: value for key, value in row.items() if key != "vector"}
    if technical:
        summary["vector_preview"] = row["vector"][:8]
    return summary


def baseline(values):
    contributions = []
    total = sum(weight for name, weight in WEIGHTS.items() if values[name] is not None)
    for name, weight in WEIGHTS.items():
        raw = values[name]
        if raw is None:
            continue
        normalized = (raw + 1) / 2 if name == "semantic_similarity" else raw
        contributions.append({"feature": name, "value": raw, "weight": weight, "normalized": normalized,
                              "points": 100 * normalized * weight / total})
    return {"version": "1.0", "label": BASELINE_LABEL, "score": min(100, sum(rule["points"] for rule in contributions)) if total else None,
            "total_applicable_weight": total, "contributions": contributions,
            "missing": [name for name in WEIGHTS if values[name] is None]}
