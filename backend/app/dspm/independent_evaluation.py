"""Compare frozen DSPM models with the baseline on separately reviewed, unseen groups."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .annotations import read_annotations, summarize
from .model_data import COLUMNS, DataError, TARGET, load
from .model_metrics import evaluate
from .model_registry import load_model
from .preparation import separated
from .provenance import provenance
from .workflow import managed_root


def independent(root, model_id):
    audit = provenance(root, model_id)
    if not audit.get("training_data") or audit["configuration"]["mode"] != "rule-proxy":
        raise DataError("The original rule-proxy exposure cannot be verified from this corpus.")
    proxy, _ = load(root, "rule-proxy")
    master = pd.concat(proxy.values(), ignore_index=True)
    known = set(master.pair_id)
    reviews = read_annotations(root / "annotations/reviewed_labels.csv", known)
    outcomes, agreement = summarize(reviews)
    eligible = [{**row, **outcomes[row["pair_id"]]} for row in master.to_dict("records")
                if row["pair_id"] in outcomes]
    parts, split, _ = separated(eligible)
    result = {"status": "blocked", "agreement": agreement, "split": split}
    if not parts:
        return result
    exposure = pd.concat([proxy["train"], proxy["validation"]], ignore_index=True)
    test = pd.DataFrame(parts["test"])
    review_development = pd.DataFrame(parts["train"] + parts["validation"])
    test = test[~test.problem_family_id.isin(exposure.problem_family_id)
                & ~test.duplicate_group.isin(exposure.duplicate_group)
                & ~test.duplicate_group.isin(review_development.duplicate_group)]
    result["eligible_test_rows"] = len(test)
    if len(test) < 3:
        return {**result, "reason": "Too few held-out reviewed rows after excluding model exposure and duplicate datasets."}
    pipeline, _ = load_model(root, model_id, allow_experimental=True)
    features = test[list(COLUMNS)]
    baseline = master.set_index("pair_id").loc[test.pair_id, TARGET].to_numpy()
    return {**result, "status": "evaluated", "test_pair_ids": test.pair_id.tolist(),
            "metrics": {"frozen_model": evaluate(test, pipeline.predict(features)),
                        "rule_baseline": evaluate(test, baseline)}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace", type=Path, default=Path("workspace"))
    cli.add_argument("--model-id", required=True)
    args = cli.parse_args()
    print(json.dumps(independent(managed_root(args.workspace), args.model_id), indent=2))
