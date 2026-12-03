"""Render real DSPM result charts and a local faculty model inspector from verified artifacts."""
import base64
import json
from html import escape

import numpy as np
import plotly.graph_objects as go

from ..ml_engine.engine import write_json
from .model_registry import directory, metadata, model_directory
from .schemas import utc
from .visualization import plt, render, trace
from .workflow import read_json


def graphs(root, model_id, prediction_run=None):
    path = model_directory(root, model_id)
    model = metadata(root, model_id)
    evaluation = read_json(path / "evaluation.json")
    comparison = evaluation["comparison"]
    observed = read_json(path / "test_predictions.json")
    actual, predicted = np.asarray(observed["actual"]), np.asarray(observed["predicted"])
    residual = predicted - actual
    history = read_json(path / "optimization_history.json")
    importance = read_json(path / "global_importance.json")
    ranking = read_json(directory(directory(root, "prediction_runs"), str(prediction_run)) / "final_ranking.json") if prediction_run else {}
    candidates = ranking.get("ranking", [])
    if ranking and ranking.get("model", {}).get("model_id") != str(model_id):
        raise ValueError("Recommendation and graph model versions must match.")
    curve = read_json(path / "learning_curve.json")
    boost = read_json(path / "xgboost_learning_history.json")
    trial_weights = read_json(path / "hyperparameter_importance.json")

    def spec(title, x, y, series, kind="bar"):
        return {"title": title, "x_label": x, "y_label": y, "series": series, "kind": kind}

    def measures(key):
        data = [(model, row["validation"].get(key) if key != "ndcg_at_5" else row["validation"]["ranking"].get(key))
                for model, row in comparison.items() if row["validation"]]
        data = [(name, value) for name, value in data if value is not None]
        return [trace("Validation", *zip(*data))] if data else []

    def duration(key):
        data = [(model, row[key]) for model, row in comparison.items() if key in row]
        return [trace("Seconds", *zip(*data))] if data else []

    def important(method):
        rows = importance.get(method, [])[:12]
        return [trace(method, [item["feature"] for item in rows], [item["importance"] for item in rows])] if rows else []

    def group_error(key):
        groups = sorted(set(observed[key]))
        values = [float(np.mean(np.abs(residual[np.array(observed[key]) == group]))) for group in groups]
        return [trace("MAE", groups, values)] if groups else []

    def trials():
        return [trace(model, [item["trial"] for item in history if item["model"] == model and item["value"] is not None],
                      [item["value"] for item in history if item["model"] == model and item["value"] is not None])
                for model in sorted({item["model"] for item in history if item["value"] is not None})]

    scores, edges = np.histogram(residual, bins=15)
    histogram = trace("Test", (edges[:-1] + edges[1:]) / 2, scores)
    histogram["bin_edges"] = list(edges)
    candidate_ids = [row["dataset_id"] for row in candidates if row["prediction"]]
    checked = [row for row in candidates if row["prediction"]]
    comparison_evidence = ranking.get("comparison")
    probes = ranking.get("sensitivity")
    dimensions = ("semantic_similarity", "target_match", "feature_overlap", "hardware_compatibility", "problem_type_match")
    ranking_metrics = {key: value for key, value in evaluation["test"]["ranking"].items()
                       if isinstance(value, float)}
    chart_specs = {
        "model_comparison_mae": spec("Validation mean absolute error", "Algorithm", "MAE (points)", measures("mae")),
        "model_comparison_rmse": spec("Validation root mean squared error", "Algorithm", "RMSE (points)", measures("rmse")),
        "model_comparison_r2": spec("Validation R²", "Algorithm", "R²", measures("r2")),
        "model_comparison_ndcg": spec("Validation ranking quality", "Algorithm", "NDCG@5", measures("ndcg_at_5")),
        "actual_vs_predicted": spec("Actual target versus predicted score", "Test target", "Predicted score", [trace("Test", actual, predicted)], "scatter"),
        "residual_plot": spec("Test residuals", "Predicted score", "Predicted minus target", [trace("Test", predicted, residual)], "scatter"),
        "error_distribution": spec("Test error distribution", "Error (points)", "Pairs", [histogram]),
        "learning_curve": spec("Grouped training size versus validation error", "Training pairs", "Validation MAE", [trace(model["algorithm"], [row["training_rows"] for row in curve], [row["validation_mae"] for row in curve])], "scatter"),
        "xgboost_learning_history": spec("XGBoost error by boosting iteration", "Iteration", "MAE", [trace(name, [row["iteration"] for row in boost if row["split"] == name], [row["mae"] for row in boost if row["split"] == name]) for name in ("train", "validation") if boost], "scatter"),
        "optimization_history": spec("Optuna grouped CV objective", "Trial", "Optimization loss", trials(), "scatter"),
        "hyperparameter_importance": spec("Optuna trial parameter importance", "Parameter", "Relative importance", [trace(name, list(weights), list(weights.values())) for name, weights in trial_weights.items()]),
        "global_feature_importance": spec("Tree model feature importance", "Transformed feature", "Model importance", important("random_forest_impurity") + important("xgboost_gain")),
        "permutation_importance": spec("Held-out permutation importance", "Transformed feature", "Increase in MAE", important("validation_permutation_mae")),
        "shap_importance": spec("Mean absolute TreeSHAP importance", "Transformed feature", "Mean absolute contribution", important("mean_absolute_shap")),
        "positive_negative_contributions": spec("Signed contributions for the top candidate", "Feature", "TreeSHAP points", [trace(checked[0]["dataset_id"], list(checked[0]["prediction"]["aggregated_contributions"]), list(checked[0]["prediction"]["aggregated_contributions"].values()))] if checked else []),
        "dataset_ranking": spec("Model ranking for compatible candidates", "Source dataset ID", "Predicted score (0–100)", [trace("Prediction", candidate_ids, [row["prediction"]["displayed_suitability_score"] for row in checked])] if checked else []),
        "candidate_feature_comparison": spec("Observed candidate inputs", "Feature", "Actual feature value", [trace(row["dataset_id"], dimensions, [row["features"][name] for name in dimensions]) for row in candidates]),
        "candidate_contribution_comparison": spec("TreeSHAP contribution comparison", "Feature", "Left minus right contribution (points)", [trace("Difference", [row["feature"] for row in comparison_evidence["features"]], [row["contribution_difference"] for row in comparison_evidence["features"]])] if comparison_evidence else []),
        "feature_sensitivity": spec("Hypothetical feature sensitivity", "Hypothetical feature overlap", "Predicted score", [trace("Perturbation", [row["value"] for row in probes["points"]], [row["displayed"] for row in probes["points"]])] if probes else [], "scatter"),
        "problem_type_error_analysis": spec("Test error by problem type", "Task type", "MAE (points)", group_error("problem_type")),
        "domain_error_analysis": spec("Test error by domain", "Domain", "MAE (points)", group_error("domain")),
        "training_duration": spec("Measured CPU training duration", "Algorithm", "Seconds", duration("duration_seconds")),
        "inference_duration": spec("Measured validation inference time", "Algorithm", "Seconds", duration("inference_seconds")),
        "ranking_metrics": spec("Test ranking metrics", "Metric", "Value", [trace("Test", list(ranking_metrics), list(ranking_metrics.values()))] if ranking_metrics else []),
    }
    version = f"{model['dataset_version']} / {model_id} / {model['readiness']}"
    if model["readiness"] == "experimental":
        for chart in chart_specs.values():
            chart["title"] += " · rule-proxy experiment" if model["experimental_target"].startswith("Phase 4 rule baseline") else " · experimental labels"
    chart_root = directory(directory(root, "model_charts", True), str(model_id), True)
    manifest = render(chart_root, chart_specs, version)
    special = special_charts(chart_root, path, checked, version)
    manifest.update(special)
    for artifact in manifest.values():
        if artifact["status"] == "generated":
            document = chart_root / artifact["json"]
            chart_data = read_json(document)
            chart_data.update(model_version=str(model_id), dataset_version=model["dataset_version"],
                              readiness=model["readiness"], evaluation_split=split_name(document.stem))
            write_json(document, chart_data)
    write_json(chart_root / "visualizations.json", manifest)
    return chart_root, manifest


def split_name(name):
    if name in {"actual_vs_predicted", "residual_plot", "error_distribution", "ranking_metrics", "problem_type_error_analysis", "domain_error_analysis"}:
        return "test"
    if name in {"optimization_history", "hyperparameter_importance", "training_duration"}:
        return "grouped training cross-validation"
    if name in {"dataset_ranking", "candidate_feature_comparison", "positive_negative_contributions", "candidate_contribution_comparison", "feature_sensitivity", "shap_waterfall"}:
        return "recommendation demo"
    if name == "xgboost_learning_history":
        return "train and validation"
    return "validation"


def special_charts(root, model_path, candidates, version):
    import shap
    sample = read_json(model_path / "shap_sample.json")
    response = {}

    def save(name, plot, observations):
        figure = plt.gcf()
        figure.text(0.99, 0.01, f"Source: ADAML DSPM · {version}", ha="right", fontsize=6)
        figure.savefig(root / "visualizations" / f"{name}.png", dpi=165, bbox_inches="tight")
        plt.close(figure)
        write_json(root / "visualization_json" / f"{name}.json",
                   {"plotly": json.loads(plot.to_json()), "observations": observations,
                    "version": version, "source": "ADAML DSPM", "generated_at": utc()})
        response[name] = {"status": "generated", "png": f"visualizations/{name}.png", "json": f"visualization_json/{name}.json"}

    inputs, values = np.asarray(sample["inputs"]), np.asarray(sample["contributions"])
    name = "shap_beeswarm"
    if len(values) < 3:
        response[name] = {"status": "unavailable", "reason": "At least three explained validation rows are needed."}
    else:
        shap.plots.beeswarm(shap.Explanation(values=values, data=inputs, feature_names=sample["names"]),
                            max_display=12, show=False)
        plt.title("Validation TreeSHAP beeswarm")
        plot = go.Figure()
        order = np.argsort(np.abs(values).mean(axis=0))[-12:]
        for i in order:
            plot.add_scatter(x=values[:, i].tolist(), y=[sample["names"][i]] * len(values), name=sample["names"][i],
                             mode="markers", marker={"color": inputs[:, i].tolist(), "colorscale": "RdBu"})
        plot.update_layout(title="Validation TreeSHAP beeswarm", xaxis_title="SHAP contribution (points)")
        save(name, plot, sample)
    name = "shap_waterfall"
    if not candidates:
        response[name] = {"status": "unavailable", "reason": "No trained-model recommendation is available."}
    else:
        row = candidates[0]["prediction"]
        values = row["aggregated_contributions"]
        shap.plots.waterfall(shap.Explanation(values=np.array(list(values.values())), base_values=row["base_prediction"],
                            feature_names=list(values)), max_display=12, show=False)
        plt.title("TreeSHAP waterfall for " + row["dataset_id"])
        plot = go.Figure(go.Waterfall(x=["Base", *values, "Raw prediction"], y=[row["base_prediction"], *values.values(), 0],
                                     measure=["absolute", *("relative" for _ in values), "total"]))
        plot.update_layout(title="Raw prediction reconstruction", yaxis_title="Suitability points")
        save(name, plot, {"dataset_id": row["dataset_id"], "base": row["base_prediction"], "contributions": values,
                          "raw": row["raw_prediction"], "displayed": row["displayed_suitability_score"]})
    return response


def report(root, model_id=None, prediction_run=None):
    target = directory(root, "reports", True) / "DSPM_Model_Training_and_Explainability_Report.html"

    def block(value):
        return "<pre>" + escape(json.dumps(value, ensure_ascii=False, indent=2)) + "</pre>"

    sections = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>ADAML DSPM Model Inspector</title>',
                '<style>body{font:16px system-ui;margin:2rem auto;max-width:1120px;padding:0 1rem;color:#17324b;background:#eef3f8}section{background:white;border:1px solid #c3d3e2;border-radius:10px;padding:1.5rem;margin:1.2rem 0}pre{background:#f2f6fa;padding:1rem;white-space:pre-wrap;overflow-wrap:anywhere}img{width:100%;height:auto}details{margin:1rem 0}</style>',
                "<h1>DSPM Model Training and Explainability</h1>",
                "<section><h2>Training dataset</h2><p>DSPM estimates dataset suitability for a structured machine-learning request. Phase 4 provides metadata evidence, feature calculations, family groups and the annotation record.</p>",
                block(read_json(root / "processed/dataset_statistics.json")),
                '<p><a href="DSPM_Data_Preparation_Report.html">Open Phase 4 evidence and feature inspector</a></p></section>']
    if not model_id:
        sections.append("<section><h2>Training readiness</h2><p>No model version selected. Reviewed evaluation requires independently annotated Phase 4 splits.</p></section>")
    else:
        model = metadata(root, model_id)
        path = model_directory(root, model_id)
        charts_root, charts = graphs(root, model_id, prediction_run)
        evaluation = read_json(path / "evaluation.json")
        validation_path = root / "training_runs" / model["run_id"] / "dataset_validation.json"
        readiness = read_json(validation_path)
        introduction = ("Rule-proxy metrics measure how well the model imitates an existing rule score. They do not establish recommendation quality."
                        if model["readiness"] == "experimental" else "Evaluation used independently annotated held-out families.")
        selected = {name: {key: data["validation"].get(key) for key in ("mae", "rmse", "r2", "spearman")}
                    | {"ndcg_at_5": data["validation"]["ranking"]["ndcg_at_5"]} for name, data in evaluation["comparison"].items() if data["validation"]}
        sections.extend(["<section><h2>Training and evaluation</h2><p>" + introduction + "</p>",
            '<p>Random Forest averages independently fitted trees. XGBoost adds trees to reduce errors. Grouped folds fit their own imputation; evaluation uses untouched families.</p>',
            block({"model": model, "partitions": readiness.get("partition_rows"), "leakage_checks": readiness.get("leakage_checks")}),
            "<h3>Validation comparison and selection</h3>", block(selected),
            "<h3>Frozen model test metrics</h3>", block({key: value for key, value in evaluation["test"].items() if key != "ranking"}),
            '<details><summary>Ranking metrics</summary>', block({key: value for key, value in evaluation["test"]["ranking"].items() if key != "per_problem"}), "</details></section>",
            "<section><h2>Global and local explainability</h2><p>TreeSHAP distributes the difference between a model reference value and its raw output across transformed inputs. Effects describe model behavior. Score clipping is documented separately.</p>",
            '<details><summary>Global importance</summary>', block(read_json(path / "global_importance.json")), "</details>"])
        if prediction_run:
            results = read_json(root / "prediction_runs" / str(prediction_run) / "final_ranking.json")
            summaries = [{"id": row["dataset_id"], "name": row["metadata"]["name"], "source": row["source"],
                          "score": row["prediction"]["displayed_suitability_score"]} for row in results["ranking"] if row["prediction"]]
            sections.extend(["<h3>Recommendation experiment</h3>", block({"queries": results["queries"], "providers": results["providers"], "ranking": summaries}),
                             '<label>Candidate <select id="candidate"></select></label><pre id="candidate-evidence"></pre>',
                             '<script id="candidates" type="application/json">',
                             json.dumps(results["ranking"], ensure_ascii=False).replace("<", "\\u003c"), "</script>",
                             """<script>
const records=JSON.parse(document.getElementById('candidates').textContent);
const choose=document.getElementById('candidate'), panel=document.getElementById('candidate-evidence');
records.forEach((row,i)=>{const item=document.createElement('option');item.value=i;item.textContent=row.metadata.name+' · '+row.dataset_id;choose.append(item);});
function selectCandidate(){panel.textContent=JSON.stringify(records[Number(choose.value)]??{},null,2);}
choose.addEventListener('change',selectCandidate);selectCandidate();
</script>""",
                             '<details><summary>Candidate comparison</summary>', block(results["comparison"]), "</details>"])
        sections.append("</section><section><h2>Graphs</h2>")
        for name, chart in charts.items():
            label = escape(name.replace("_", " ").title())
            if chart["status"] == "generated":
                png = charts_root / chart["png"]
                content = base64.b64encode(png.read_bytes()).decode("ascii")
                link = png.relative_to(root).as_posix()
                sections.append(f'<figure><img loading="lazy" src="data:image/png;base64,{content}" alt="{label}"><figcaption><a href="../{link}">{label}</a></figcaption></figure>')
            else:
                sections.append(f"<p>{label} · {escape(chart['reason'])}</p>")
        trace = f"../training_runs/{model['run_id']}/execution.log"
        sections.extend([f'</section><section><h2>Execution traces</h2><a href="{trace}">Training execution log</a>'])
        if prediction_run:
            sections.append(f' · <a href="../prediction_runs/{prediction_run}/execution.log">Prediction execution log</a>')
        sections.append("<p>Reproduce with the DSPM model CLI using the recorded version, seed, feature schema and training options.</p></section>")
    sections.append("""<section id="live" hidden><h2>Live dataset recommendation</h2>
<form id="recommend"><label>Machine-learning requirement <input name="problem" maxlength="1000" required></label>
<label>Target <input name="target" maxlength="200"></label>
<label>Domain <input name="domain" maxlength="100"></label>
<label>Task <select name="task"><option>binary_classification</option><option>multiclass_classification</option><option>regression</option><option>clustering</option></select></label>
<label>Model ID <input name="model" maxlength="36"></label>
<label><input type="checkbox" name="experimental">Allow experimental model</label>
<button>Search and rank</button></form><pre id="live-results" aria-live="polite"></pre></section>
<script>
if(location.protocol==='http:'||location.protocol==='https:'){
 const section=document.getElementById('live'), form=document.getElementById('recommend'), output=document.getElementById('live-results');
 section.hidden=false;
 form.addEventListener('submit',async event=>{
  event.preventDefault(); const fields=new FormData(form); const button=form.querySelector('button');
  button.disabled=true; output.textContent='Searching real providers and calculating available evidence…';
  try{
   const response=await fetch('/api/dspm/rank',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
    problem_statement:fields.get('problem'),domain:fields.get('domain'),target:fields.get('task')==='clustering'?null:fields.get('target')||null,
    problem_type:fields.get('task'),model_id:fields.get('model')||null,allow_experimental:fields.has('experimental')
   })});
   output.textContent=JSON.stringify(await response.json(),null,2);
  }catch(error){output.textContent=String(error);}finally{button.disabled=false;}
 });
}
</script>""")
    target.write_text("\n".join(sections) + "</html>", encoding="utf-8")
    return target
