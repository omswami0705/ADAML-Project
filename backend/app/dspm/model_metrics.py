"""Measure suitability errors and within-problem ranking on a common set of eligible pairs."""
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate(frame, predictions):
    actual = frame.suitability_score.to_numpy(float)
    predicted = np.asarray(predictions, dtype=float)
    if len(actual) != len(predicted) or not len(actual) or not np.isfinite(predicted).all():
        raise ValueError("Predictions must be finite and cover every evaluation row.")
    mse = float(mean_squared_error(actual, predicted))
    variable = len(actual) >= 2 and np.ptp(actual) > 0 and np.ptp(predicted) > 0
    metrics = {"rows": len(actual), "mae": float(mean_absolute_error(actual, predicted)), "mse": mse,
               "rmse": mse ** 0.5, "r2": float(r2_score(actual, predicted)) if len(actual) >= 2 and np.ptp(actual) > 0 else None,
               "spearman": float(spearmanr(actual, predicted).statistic) if variable else None,
               "pearson": float(pearsonr(actual, predicted).statistic) if variable else None}
    per_problem = []
    skipped = {}
    data = frame[["problem_id", "pair_id"]].assign(actual=actual, predicted=predicted)
    for problem, group in data.groupby("problem_id", sort=True):
        n = len(group)
        if n < 3 or group.actual.nunique() < 2:
            skipped[problem] = "fewer_than_three_pairs" if n < 3 else "no_label_variation"
            continue
        ordered = group.sort_values(["predicted", "pair_id"], ascending=[False, True])
        ideal = group.sort_values(["actual", "pair_id"], ascending=[False, True])
        scores = ordered.actual.to_numpy()
        grades = ideal.actual.to_numpy()
        positives = scores >= 75
        item = {"problem_id": problem, "candidates": n}
        for k in (3, 5, 6):
            weights = 1 / np.log2(np.arange(min(k, n)) + 2)
            denominator = float(np.dot(grades[:k], weights))
            item[f"ndcg_at_{k}"] = float(np.dot(scores[:k], weights) / denominator) if n >= k and denominator else None
        item["precision_at_5"] = float(positives[:5].mean()) if n >= 5 else None
        item["recall_at_5"] = float(positives[:5].sum() / positives.sum()) if n >= 5 and positives.any() else None
        found = np.flatnonzero(positives)
        item["mrr"] = float(1 / (found[0] + 1)) if len(found) else None
        item["top1_agreement"] = float(scores[0] == grades[0])
        item["top3_agreement"] = len(set(ordered.pair_id[:3]) & set(ideal.pair_id[:3])) / 3
        per_problem.append(item)
    names = ("ndcg_at_3", "ndcg_at_5", "ndcg_at_6", "precision_at_5", "recall_at_5", "mrr", "top1_agreement", "top3_agreement")
    series = {name: [item[name] for item in per_problem if item[name] is not None] for name in names}
    metrics["ranking"] = {**{name: float(np.mean(values)) if values else None for name, values in series.items()},
                          "groups_by_metric": {name: len(values) for name, values in series.items()},
                          "groups": len(per_problem), "skipped": skipped, "per_problem": per_problem}
    return metrics
