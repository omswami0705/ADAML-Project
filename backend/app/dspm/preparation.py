"""Check DSPM corpus quality and build independently reviewed, leakage-aware splits."""
import hashlib
from collections import Counter
from itertools import combinations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from ..dataset_engine.discovery import FEATURES
from .features import validate_vector

SPLITS = ("train", "validation", "test")


def separated(rows, seed=42, accepted_sources=None):
    sources = {"human"} if accepted_sources is None else accepted_sources
    statuses = {"human": "reviewed", "provisional": "provisional", "weak": "weak"}
    reviewed = [row for row in rows if row["label_source"] in sources and row["review_status"] == statuses[row["label_source"]]]
    groups = {row["problem_family_id"] for row in reviewed}
    manifest = {"status": "incomplete", "seed": seed, "group": "problem_family_id", "target_proportions": [0.7, 0.15, 0.15],
                "reviewed_rows": len(reviewed), "reviewed_families": len(groups), "reason": "At least 15 reviewed pairs across 5 families are required."}
    if len(reviewed) < 15 or len(groups) < 5:
        return {}, manifest, {}
    assignments = None
    best = float("inf")
    family_labels = [row["problem_family_id"] for row in reviewed]
    for train, rest in GroupShuffleSplit(n_splits=30, test_size=0.3, random_state=seed).split(reviewed, groups=family_labels):
        for val, test in GroupShuffleSplit(n_splits=5, test_size=0.5, random_state=seed).split(rest, groups=[family_labels[index] for index in rest]):
            portions = (train, rest[val], rest[test])
            if min(map(len, portions)) < 3:
                continue
            distribution = sum(abs(len(indices) / len(reviewed) - proportion)
                               for indices, proportion in zip(portions, (0.7, 0.15, 0.15), strict=True))
            diversity = sum(len({reviewed[index]["problem_type"] for index in indices}) for indices in portions)
            objective = distribution - diversity * 0.015
            if objective < best:
                assignments, best = portions, objective
    if assignments is None:
        manifest["reason"] = "Grouped partitions could not supply at least three reviewed rows in each split."
        return {}, manifest, {}
    split = {name: [reviewed[index] for index in indices] for name, indices in zip(SPLITS, assignments, strict=True)}
    partitions = {name: {row["problem_family_id"] for row in values} for name, values in split.items()}
    if any(partitions[left] & partitions[right] for left, right in combinations(SPLITS, 2)):
        raise ValueError("Problem family leakage detected.")
    identifiers = [row["pair_id"] for values in split.values() for row in values]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate supervised pair detected.")
    manifest.update(status="complete", reason=None,
        partitions={name: {"families": sorted(partitions[name]), "rows": len(split[name])} for name in SPLITS},
        excluded_non_human=len(rows) - len(reviewed), family_overlap=False, duplicate_pair_overlap=False)
    prior = {row["duplicate_group"] for name in ("train", "validation") for row in split[name]}
    disjoint = [row for row in split["test"] if row["duplicate_group"] not in prior]
    disjoint_verified = len(disjoint) >= 3 and not prior & {row["duplicate_group"] for row in disjoint}
    manifest["dataset_disjoint"] = {"status": "complete" if disjoint_verified else "incomplete", "rows": len(disjoint),
                                    "definition": "Test rows exclude known duplicate groups from train and validation.",
                                    "excluded_test_pairs": sorted({row["pair_id"] for row in split["test"]} - {row["pair_id"] for row in disjoint})}
    return split, manifest, {"dataset_disjoint_test": disjoint} if disjoint_verified else {}


def quality(problems, catalog, pairs, rows, annotations):
    def duplicates(values):
        return sorted(key for key, count in Counter(values).items() if count > 1)

    bad = []
    for row in rows:
        try:
            validate_vector({name: row[name] for name in FEATURES})
        except ValueError:
            bad.append(row["pair_id"])
    labels = Counter(row["label_source"] for row in rows)
    frame = pd.DataFrame(rows, columns=[*FEATURES, "suitability_score"]).apply(pd.to_numeric)
    correlation = frame[list(FEATURES)].corr(min_periods=3)
    alerts = []
    for x, y in combinations(FEATURES, 2):
        value = correlation.at[x, y]
        if not pd.isna(value) and abs(value) >= 0.9:
            alerts.append({"features": [x, y], "pearson": float(value)})
    target_correlation = frame.corr(min_periods=3)["suitability_score"]
    potential_leakage = {name: float(target_correlation[name]) for name in FEATURES
                         if not pd.isna(target_correlation[name]) and abs(target_correlation[name]) >= 0.98}
    bins = Counter(min(9, int(row["suitability_score"] // 10)) * 10 for row in rows if row["suitability_score"] is not None)
    possible_duplicate_datasets = duplicates(item.duplicate_group for item in catalog)
    return {
        "duplicate_problem_statements": duplicates(item.requirements.problem_statement for item in problems),
        "duplicate_catalog_ids": duplicates(f"{item.metadata.provider}:{item.metadata.dataset_id}" for item in catalog),
        "possible_duplicate_dataset_groups": possible_duplicate_datasets,
        "duplicate_pairs": duplicates(f"{item.problem_id}:{item.dataset_id}" for item in pairs),
        "missing_by_feature": {name: sum(row[name] is None for row in rows) for name in FEATURES},
        "invalid_feature_pairs": bad, "constant_features": [name for name in FEATURES if frame[name].nunique() == 1],
        "high_correlations": alerts, "potential_target_leakage_correlations": potential_leakage,
        "domain_distribution": dict(Counter(row["domain"] for row in rows)), "task_distribution": dict(Counter(row["problem_type"] for row in rows)),
        "label_sources": dict(labels), "score_decile_counts": dict(bins),
        "weak_share_of_labeled": labels["weak"] / max(1, len(rows) - labels["pending"]),
        "annotation_quality": annotations,
        "split_exclusion_policy": "Pending, provisional, weak and conflicting labels are excluded from supervised splits.",
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
