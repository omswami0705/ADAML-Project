"""Audit blinded reviewer batches and record independent DSPM evaluation readiness."""
import csv
import json
from pathlib import Path

from backend.app.dspm.annotations import read_annotations


def main():
    root = Path("workspace/dspm")
    annotations = root / "annotations"
    output = Path("workspace/reports/final")
    output.mkdir(parents=True, exist_ok=True)

    def rows(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    statistics = json.loads((root / "processed/dataset_statistics.json").read_text(encoding="utf-8"))
    split = json.loads((root / "processed/split_manifest.json").read_text(encoding="utf-8"))
    known = {row["pair_id"] for row in rows(root / "processed/dspm_master_dataset.csv")}
    imported = {key: read_annotations(annotations / (name + "_labels.csv"), known, key)
                for key, name in (("human", "reviewed"), ("provisional", "provisional"), ("weak", "weak"))}
    completed = {(row.pair_id, row.reviewer_id.casefold()) for row in imported["human"]}
    batches, unique = [], set()
    for index, file in enumerate(sorted(annotations.glob("annotation_batch_*.csv")), 1):
        assigned = {row["pair_id"] for row in rows(file)}
        reviewer = f"reviewer-{index:02}"
        count = sum((pair, reviewer) in completed for pair in assigned)
        batches.append(dict(file=file.name, reviewer=reviewer, assigned=len(assigned), completed=count, remaining=len(assigned)-count))
        unique.update(assigned)
    records = {
        "independent_labeling_status": {
            "corpus": statistics, "imported_by_source": {name: len(items) for name, items in imported.items()},
            "partitions": {name: split.get("partitions", {}).get(name, {}).get("rows", 0)
                           for name in ("train", "validation", "test")},
            "unique_assigned": len(unique), "repeated_slots": sum(batch["assigned"] for batch in batches) - len(unique),
            "batches": batches,
        },
        "dspm_independent_evaluation": {
            "status": "blocked" if split["status"] != "complete" else "awaiting evaluation",
            "reason": split["reason"], "current_model": "experimental rule proxy",
        },
    }
    for name, data in records.items():
        (output / (name + ".json")).write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
