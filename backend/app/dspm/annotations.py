"""Build blinded annotation CSVs, import validated evidence and measure reviewer agreement."""
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from .schemas import Annotation, utc

FIELDS = ("pair_id", "problem_statement", "dataset_name", "dataset_description", "available_features",
          "requested_target", "available_target", "row_count", "column_count", "missing_value_percentage",
          "dataset_source_url", "license", "suitability_score", "explanation", "reviewer_id", "review_status", "confidence")
REVIEW_FIELDS = tuple(Annotation.model_fields)


def write_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def spreadsheet_text(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def has_reviews(path):
    if not path.exists():
        return False
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return any((row.get("suitability_score") or "").strip() for row in csv.DictReader(stream))


def prepare(directory, pairs, problems, catalog):
    ranked = sorted(pairs, key=lambda pair: (pair.problem_id, pair.pair_id))
    by_problem = defaultdict(list)
    for pair in ranked:
        by_problem[pair.problem_id].append(pair)
    pool = []
    for pass_index in range(2):
        for index, group in enumerate(by_problem.values()):
            categories = ("relevant", "partial", "hard_negative", "unrelated")
            preferred = categories[(index + pass_index * 2) % len(categories)]
            available = [pair for pair in group if pair not in pool]
            if available:
                pool.append(next((pair for pair in available if pair.category == preferred), available[0]))
    # Reserve ten repeated reviews. This makes agreement measurable while covering 190 pairs.
    chosen = pool[:190]
    rows = []
    for pair in chosen:
        problem, dataset = problems[pair.problem_id], catalog[pair.dataset_id].metadata
        row = {"pair_id": pair.pair_id, "problem_statement": problem.requirements.problem_statement,
               "dataset_name": dataset.name, "dataset_description": dataset.description,
               "available_features": ", ".join(dataset.feature_names), "requested_target": problem.target_description,
               "available_target": dataset.target_column, "row_count": dataset.row_count, "column_count": dataset.column_count,
               "missing_value_percentage": dataset.missing_value_percentage, "dataset_source_url": dataset.source_url, "license": dataset.license}
        rows.append({key: spreadsheet_text(value) for key, value in row.items()})
    template = directory / "annotation_template.csv"
    if not has_reviews(template):
        write_csv(template, rows, FIELDS)
    batches = [rows[index::4] for index in range(4)]
    for index, row in enumerate(rows[:10]):
        batches[(index + 1) % 4].append(row)
    preserved = []
    for index, batch in enumerate(batches, 1):
        path = directory / f"annotation_batch_{index:02}.csv"
        if has_reviews(path):
            preserved.append(path.name)
        else:
            write_csv(path, batch, FIELDS)
    for name in ("reviewed_labels", "provisional_labels", "weak_labels"):
        path = directory / f"{name}.csv"
        if not path.exists():
            write_csv(path, [], REVIEW_FIELDS)
    return {"unique_pairs_assigned": len(rows), "review_slots": sum(map(len, batches)),
            "batch_counts": list(map(len, batches)), "preserved_reviewed_batches": preserved}


def read_annotations(path, known, default_source="human"):
    if not path.exists():
        return []
    status = {"human": "reviewed", "weak": "weak", "provisional": "provisional"}
    records = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            if not (row.get("suitability_score") or "").strip():
                if (row.get("review_status") or "").strip() not in ("", "pending"):
                    raise ValueError(f"Annotation row {line} has a review status but no score.")
                continue
            payload = {key: row[key] for key in REVIEW_FIELDS if row.get(key)}
            if not payload.get("review_status"):
                raise ValueError(f"Annotation row {line} must include an explicit review status.")
            payload.setdefault("source", default_source)
            payload.setdefault("timestamp", utc())
            try:
                entry = Annotation.model_validate(payload)
            except ValueError as error:
                raise ValueError(f"Invalid annotation row {line}: {error}") from None
            if entry.pair_id not in known or entry.review_status != status[entry.source] or entry.source != default_source:
                raise ValueError(f"Annotation row {line} has an unknown pair or inconsistent source/status.")
            if entry.source != "human" and (not entry.model_or_rule or
               (entry.source == "provisional" and entry.model_or_rule != "qwen3:1.7b")):
                raise ValueError(f"Annotation row {line} requires permitted model or rule provenance.")
            key = (entry.pair_id, entry.reviewer_id.casefold())
            if key in seen:
                raise ValueError(f"Duplicate annotation by the same reviewer on row {line}.")
            seen.add(key)
            records.append(entry)
    return records


def import_reviews(directory, source, known, provenance="human"):
    destination = directory / {"human": "reviewed_labels.csv", "provisional": "provisional_labels.csv", "weak": "weak_labels.csv"}[provenance]
    existing = read_annotations(destination, known, provenance)
    incoming = read_annotations(source, known, provenance)
    keys = {(item.pair_id, item.reviewer_id.casefold()) for item in existing}
    if any((item.pair_id, item.reviewer_id.casefold()) in keys for item in incoming):
        raise ValueError("A reviewer already annotated one of the imported pairs.")
    write_csv(destination, [row.model_dump() for row in existing + incoming], REVIEW_FIELDS)
    return len(incoming)


def summarize(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[record.pair_id].append(record)
    outcomes, conflicts, differences = {}, [], []
    reviewed_multiple = 0
    for pair, candidates in grouped.items():
        human = [item for item in candidates if item.source == "human"]
        if len(human) > 1:
            reviewed_multiple += 1
            differences.extend(abs(a.suitability_score - b.suitability_score) for a, b in combinations(human, 2))
            if max(row.suitability_score for row in human) - min(row.suitability_score for row in human) > 25:
                conflicts.append(pair)
                continue
        selected = human or [item for item in candidates if item.source == "provisional"] or candidates
        confidence = [item.confidence for item in selected if item.confidence is not None]
        outcomes[pair] = {"suitability_score": sum(item.suitability_score for item in selected) / len(selected),
                          "label_source": selected[0].source,
                          "review_status": selected[0].review_status,
                          "annotation_confidence": sum(confidence) / len(confidence) if confidence else None}
    return outcomes, {"conflicts": conflicts, "multiply_reviewed_pairs": reviewed_multiple,
                      "reviewer_mean_absolute_difference": sum(differences) / len(differences) if differences else None,
                      "individual_annotations": len(records)}
