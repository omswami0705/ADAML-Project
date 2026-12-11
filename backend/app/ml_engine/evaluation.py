"""Compute real sklearn metrics and bounded Plotly-ready series for local ML runs."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, calinski_harabasz_score, classification_report,
    confusion_matrix, davies_bouldin_score, f1_score, mean_absolute_error,
    mean_absolute_percentage_error, mean_squared_error, precision_recall_curve, precision_score, r2_score,
    recall_score, roc_auc_score, roc_curve, silhouette_score,
)

from .data import clean_json


def classify(target, predicted, probabilities, labels):
    indices = list(range(len(labels)))
    matrix = confusion_matrix(target, predicted, labels=indices)
    metrics = {
        "accuracy": accuracy_score(target, predicted),
        "balanced_accuracy": balanced_accuracy_score(target, predicted),
        "precision_macro": precision_score(target, predicted, average="macro", zero_division=0),
        "recall_macro": recall_score(target, predicted, average="macro", zero_division=0),
        "f1_macro": f1_score(target, predicted, average="macro", zero_division=0),
        "f1_weighted": f1_score(target, predicted, average="weighted", zero_division=0),
        "confusion_matrix": matrix,
        "classification_report": classification_report(target, predicted, labels=indices, output_dict=True, zero_division=0),
        "roc_auc": None,
    }
    if len(labels) == 2:
        minority = int(np.argmin(matrix.sum(axis=1)))
        support = matrix[minority].sum()
        metrics["minority_recall"] = matrix[minority, minority] / support if support else None
    curves = []
    pr_curve = []
    if probabilities is not None and len(np.unique(target)) == len(labels):
        if len(labels) == 2:
            is_minority = target == minority
            score = probabilities[:, minority]
            metrics["pr_auc_average_precision"] = average_precision_score(is_minority, score)
            precision, recall, _ = precision_recall_curve(is_minority, score)
            sampled = np.linspace(0, len(precision) - 1, min(200, len(precision)), dtype=int)
            pr_curve.append({"name": labels[minority], "x": recall[sampled], "y": precision[sampled]})
        scores = probabilities[:, 1] if len(labels) == 2 else probabilities
        metrics["roc_auc"] = roc_auc_score(target, scores, multi_class="ovr", average="macro")
        for index in ([1] if len(labels) == 2 else indices[:12]):
            fpr, tpr, _ = roc_curve(target == index, probabilities[:, index])
            sampled = np.linspace(0, len(fpr) - 1, min(200, len(fpr)), dtype=int)
            curves.append({"name": labels[index], "x": fpr[sampled], "y": tpr[sampled]})
    charts = {
        "confusion_matrix": {"type": "heatmap", "x": labels, "y": labels, "z": matrix},
        "class_distribution": {"type": "bar", "x": labels, "y": matrix.sum(axis=1)},
        "roc": curves, "precision_recall": pr_curve,
    }
    return clean_json(metrics), clean_json(charts)


def regress(target, predicted):
    mse = mean_squared_error(target, predicted)
    residuals = target - predicted
    sample = np.linspace(0, len(target) - 1, min(500, len(target)), dtype=int)
    metrics = {
        "mae": mean_absolute_error(target, predicted), "mse": mse,
        "rmse": np.sqrt(mse), "r2": r2_score(target, predicted),
        "mape": mean_absolute_percentage_error(target, predicted) if np.all(target != 0) else None,
    }
    return clean_json(metrics), clean_json({
        "actual_vs_predicted": {"x": target[sample], "y": predicted[sample], "mode": "markers"},
        "residuals": {"x": residuals[sample], "type": "histogram"},
    })


def cluster(values, labels, seed):
    groups, counts = np.unique(labels, return_counts=True)
    present = labels != -1
    non_noise_groups = groups[groups != -1]
    metrics = {
        "clusters": len(non_noise_groups), "cluster_sizes": dict(zip(groups, counts)),
        "noise_percentage": float(100 * (1 - present.mean())),
        "silhouette": None, "davies_bouldin": None, "calinski_harabasz": None,
    }
    clean_values, clean_labels = values[present], labels[present]
    if 2 <= len(non_noise_groups) < len(clean_labels):
        metrics["davies_bouldin"] = davies_bouldin_score(clean_values, clean_labels)
        metrics["calinski_harabasz"] = calinski_harabasz_score(clean_values, clean_labels)
        rng = np.random.default_rng(seed)
        if len(clean_labels) > 1000:
            _, representatives = np.unique(clean_labels, return_index=True)
            remaining = np.setdiff1d(np.arange(len(clean_labels)), representatives)
            if len(representatives) >= 1000:
                return clean_json(metrics)
            pick = np.r_[representatives, rng.choice(remaining, 1000 - len(representatives), replace=False)]
            clean_values, clean_labels = clean_values[pick], clean_labels[pick]
        if len(np.unique(clean_labels)) < len(clean_labels):
            metrics["silhouette"] = silhouette_score(clean_values, clean_labels)
    return clean_json(metrics)


def cluster_charts(values, labels):
    sample = np.linspace(0, len(values) - 1, min(600, len(values)), dtype=int)
    selected = values[sample]
    positions = PCA(2, svd_solver="full").fit_transform(selected) if selected.shape[1] > 1 else np.c_[selected, np.zeros(len(selected))]
    groups, counts = np.unique(labels, return_counts=True)
    return clean_json({
        "cluster_distribution": {"type": "bar", "x": groups, "y": counts},
        "projection": [
            {"name": str(group), "x": positions[labels[sample] == group, 0],
             "y": positions[labels[sample] == group, 1], "mode": "markers"}
            for group in np.unique(labels[sample])[:40]
        ],
    })
