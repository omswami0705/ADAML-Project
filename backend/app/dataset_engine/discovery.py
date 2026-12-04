"""Build deterministic queries, deduplicate provider records and extract unscored DSPM features."""
import re
from urllib.parse import urlsplit

from ..ml_engine.config import Limits
from .schemas import Compatibility, FeatureVector, Metadata, Requirements

STOP = set("a an the to using for predict whether will is of and dataset data model build from with".split())
FEATURES = (
    "semantic_similarity", "problem_type_match", "target_match", "feature_overlap",
    "domain_match", "row_count", "column_count", "missing_value_ratio", "duplicate_ratio",
    "class_balance_score", "hardware_compatibility", "dataset_size_mb",
    "metadata_completeness", "download_availability", "license_availability",
)


def words(value):
    return set(re.findall(r"[^\W_]+", (value or "").casefold())) - STOP


def queries(requirements: Requirements):
    statement = " ".join(re.findall(r"[^\W_]+", requirements.problem_statement.casefold()))
    short = " ".join(token for token in statement.split() if token not in STOP)
    topic = set(statement.split())
    churn = {"customer", "telecom"} <= topic and bool({"leave", "churn", "cancel"} & topic)
    candidates = [
        *(("Telco-Customer-Churn", "churn") if churn else ()),
        " ".join(filter(None, (requirements.domain, requirements.target, requirements.geography))),
        short,
        requirements.domain or requirements.target or requirements.characteristics or " ".join(requirements.expected_features[:2]),
    ]
    return list(dict.fromkeys(query.strip().casefold()[:120] for query in candidates if query.strip()))[:3] or ["tabular"]


def canonical(url):
    parsed = urlsplit(url or "")
    return (parsed.hostname.removeprefix("www."), parsed.path.rstrip("/")) if parsed.hostname else None


def equivalence(left: Metadata, right: Metadata):
    if (left.provider, left.dataset_id) == (right.provider, right.dataset_id):
        return True
    url = canonical(left.source_url)
    if url and url == canonical(right.source_url):
        return True
    return (
        left.provider != right.provider and words(left.name) == words(right.name) and bool(words(left.name))
        and left.row_count is not None and left.column_count is not None
        and (left.row_count, left.column_count) == (right.row_count, right.column_count)
        and bool(left.feature_names) and left.feature_names == right.feature_names
    )


def assess(meta: Metadata, requirements: Requirements, limits: Limits):
    errors, matches, missing, notes = [], [], [], []
    if meta.file_format and meta.file_format.lower() not in {"csv", "arff", "zip"}:
        errors.append("Unsupported tabular file format.")
    if meta.download_available is False:
        errors.append("Provider reports that acquisition is unavailable.")
    if meta.row_count is not None and not 12 <= meta.row_count <= limits.max_rows:
        errors.append("Row count falls outside the ML engine limits.")
    if meta.column_count is not None and meta.column_count > limits.max_columns:
        errors.append("Column count exceeds the configured limit.")
    if meta.file_size_bytes is not None and meta.file_size_bytes > limits.max_file_mb * 1024**2:
        errors.append("Reported file size exceeds the acquisition limit.")
    if requirements.problem_type and meta.supported_problem_types:
        if requirements.problem_type in meta.supported_problem_types:
            matches.append("Problem type matches provider metadata.")
        else:
            notes.append("Provider task differs; confirm a suitable target before training.")
    if requirements.target and words(requirements.target) == words(meta.target_column):
        matches.append("Target matches the requested target.")
    elif requirements.target and meta.target_column:
        notes.append("Provider target differs; review the available columns.")
    for key in ("license", "row_count", "column_count", "file_format", "download_available"):
        if getattr(meta, key) is None:
            missing.append(key)
    if requirements.problem_type and not meta.supported_problem_types:
        missing.append("supported_problem_types")
    if requirements.target and not meta.target_column:
        missing.append("target_column")
    keywords = words(" ".join((requirements.problem_statement, requirements.domain, requirements.geography,
                                requirements.characteristics, requirements.target or "", *requirements.expected_features)))
    overlap = sorted(keywords & words(f"{meta.name} {meta.description or ''}"))
    if overlap:
        matches.append("Matching keywords: " + ", ".join(overlap[:12]))
    if requirements.domain and not words(requirements.domain) & words(f"{meta.domain or ''} {meta.name} {meta.description or ''}"):
        notes.append("Domain match could not be established.")
    if requirements.preferred_rows and meta.row_count is not None and meta.row_count < requirements.preferred_rows:
        notes.append("Fewer rows than preferred.")
    status = ("incompatible" if errors else "compatible" if not missing and not notes
              else "potentially_compatible" if matches or meta.file_format else "insufficient_information")
    return Compatibility(status=status, reasons=errors + notes, matches=matches, missing=missing)


def features(meta: Metadata, requirements: Requirements, limits: Limits):
    distribution = list((meta.class_distribution or {}).values())
    requested = set().union(*(words(name) for name in requirements.expected_features))
    available = set().union(*(words(name) for name in meta.feature_names))
    counts = (meta.row_count, meta.column_count, meta.file_size_bytes)
    caps = (limits.max_rows, limits.max_columns, limits.max_file_mb * 1024**2)
    hardware = (0 if any(value is not None and value > cap for value, cap in zip(counts, caps))
                else 1 if all(value is not None for value in counts) else None)
    complete = sum(value is not None for value in (
        meta.description, meta.license, meta.row_count, meta.column_count, meta.file_size_bytes,
        meta.target_column, meta.file_format, meta.download_available,
    )) / 8
    values = [
        None,
        int(requirements.problem_type in meta.supported_problem_types) if requirements.problem_type and meta.supported_problem_types else None,
        int(words(requirements.target) == words(meta.target_column)) if requirements.target and meta.target_column else None,
        len(requested & available) / len(requested) if requested and available else None,
        int(bool(words(requirements.domain) & words(meta.domain))) if requirements.domain and meta.domain else None,
        meta.row_count, meta.column_count,
        meta.missing_value_percentage / 100 if meta.missing_value_percentage is not None else None,
        meta.duplicate_percentage / 100 if meta.duplicate_percentage is not None else None,
        min(distribution) / max(distribution) if len(distribution) > 1 and max(distribution) else None,
        hardware,
        meta.file_size_bytes / 1024**2 if meta.file_size_bytes is not None else None,
        complete, int(meta.download_available) if meta.download_available is not None else None,
        int(bool(meta.license)),
    ]
    fields = [None, "supported_problem_types", "target_column", "feature_names", "domain",
              "row_count", "column_count", "missing_value_percentage", "duplicate_percentage",
              "class_distribution", None, "file_size_bytes", None, "download_available", "license"]
    return FeatureVector(names=list(FEATURES), values=values, missing=[value is None for value in values],
                         provenance=[None if value is None else meta.metadata_provenance.get(field, meta.provider)
                                     if field else "derived" for value, field in zip(values, fields)])
