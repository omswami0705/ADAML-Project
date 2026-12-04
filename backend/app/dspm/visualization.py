"""Export aligned Matplotlib PNG and Plotly JSON charts from actual DSPM preparation records."""
import base64
import csv
import json
from collections import Counter
from html import escape
from itertools import islice

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..dataset_engine.discovery import FEATURES
from ..ml_engine.data import clean_json
from ..ml_engine.engine import write_json
from .schemas import BASELINE_LABEL, utc

COLORS = ("#285c87", "#b66731", "#218374", "#80569d")


def trace(name, x, y):
    return {"name": name, "x": list(x), "y": list(y)}


def chart_specs(problems, catalog, rows, examples, splits):
    overview = Counter(problem.requirements.problem_type.value for problem in problems)
    domains = sorted({problem.requirements.domain for problem in problems})
    by_domain = Counter(problem.requirements.domain for problem in problems)
    pair_domains = Counter(row["domain"] for row in rows)
    providers = Counter(row.metadata.provider for row in catalog)
    source_names = ("human", "provisional", "weak")
    labeled = {key: [row for row in rows if row["label_source"] == key and row["suitability_score"] is not None] for key in source_names}
    label_counts = Counter(row["label_source"] for row in rows)
    all_values = lambda key: [row[key] for row in rows if row[key] is not None]
    frame = pd.DataFrame(rows, columns=FEATURES).apply(pd.to_numeric)
    score_bins = np.linspace(0, 100, 11)

    def spec(title, x, y, series, kind="bar", **extra):
        return {"title": title, "x_label": x, "y_label": y, "series": series, "kind": kind, **extra}

    def histogram(values, edges, name):
        amounts, boundaries = np.histogram(values, bins=edges)
        group = trace(name, (boundaries[1:] + boundaries[:-1]) / 2, amounts)
        group["bin_edges"] = list(boundaries)
        return group

    def scatter(feature):
        return [trace(key, [row[feature] for row in group if row[feature] is not None],
                      [row["suitability_score"] for row in group if row[feature] is not None])
                for key, group in labeled.items() if any(row[feature] is not None for row in group)]

    def size_hist(values, name):
        return histogram(np.log10(values), 10, name)

    numerical = [row.metadata.row_count for row in catalog if row.metadata.row_count]
    sizes = [row.metadata.file_size_bytes / 1024**2 for row in catalog if row.metadata.file_size_bytes]
    similarity = all_values("semantic_similarity")
    scores = [histogram([row["suitability_score"] for row in group], score_bins, key) for key, group in labeled.items() if group]
    correlation = frame.corr(min_periods=3).to_numpy()
    checked = [example for example in examples if example["baseline"]["score"] is not None]
    ordered = sorted(checked, key=lambda item: item["baseline"]["score"], reverse=True)
    values = ["semantic_similarity", "target_match", "feature_overlap", "domain_match", "problem_type_match", "hardware_compatibility"]
    comparisons = [{"name": item["pair"]["dataset_id"], "x": values, "y": [item["values"][name] for name in values]} for item in examples]
    names = list(splits)
    return {
        "problem_type_distribution": spec("Problem type distribution", "Problem type", "Statements", [trace("Statements", list(overview), list(overview.values()))] if overview else []),
        "domain_distribution": spec("Problem statements and candidate pairs by domain", "Domain", "Records", [trace("Problems", domains, [by_domain[name] for name in domains]), trace("Pairs", domains, [pair_domains[name] for name in domains])] if domains else []),
        "provider_distribution": spec("Dataset provider distribution", "Provider", "Datasets", [trace("Datasets", list(providers), list(providers.values()))] if providers else []),
        "suitability_distribution": spec("Suitability annotation distribution", "Annotated score (0–100)", "Pairs", scores),
        "annotation_distribution": spec("Annotation sources", "Source", "Pairs", [trace("Pairs", list((*source_names, "pending")), [label_counts[name] for name in (*source_names, "pending")])]),
        "missing_features": spec("Unavailable or non-applicable feature values", "Input feature", "Missing values (%)", [trace("Missing", FEATURES, [100 * frame[name].isna().mean() for name in FEATURES])] if rows else []),
        "feature_correlation_heatmap": spec("Pearson feature correlations (associations, not importance)", "Feature", "Feature", [{"x": FEATURES, "y": FEATURES, "z": clean_json(correlation)}] if np.isfinite(correlation).any() else [], kind="heatmap"),
        "semantic_similarity_distribution": spec("Nomic cosine similarity distribution", "Cosine similarity", "Pairs", [histogram(similarity, np.linspace(-1, 1, 21), "Pairs")] if similarity else []),
        "similarity_vs_suitability": spec("Semantic similarity and annotated suitability", "Cosine similarity", "Annotated score", scatter("semantic_similarity"), kind="scatter"),
        "feature_overlap_vs_suitability": spec("Feature overlap and annotated suitability", "Feature overlap fraction", "Annotated score", scatter("feature_overlap"), kind="scatter"),
        "dataset_size_distribution": spec("Dataset size distribution", "log10 of rows or file size in MiB", "Datasets", [size_hist(values, name) for name, values in (("Rows", numerical), ("MiB", sizes)) if values]),
        "candidate_feature_comparison": spec("Candidate feature comparison for one problem", "Feature", "Observed feature value", comparisons),
        "baseline_ranking": spec(BASELINE_LABEL, "Candidate dataset", "Rule-based score (0–100)", [trace("Score", [item["pair"]["dataset_id"] for item in ordered], [item["baseline"]["score"] for item in ordered])] if ordered else []),
        "split_distribution": spec("Human-reviewed split distribution", "Split", "Count", [trace(name, names, counts) for name, counts in (
            ("Rows", [len(splits[name]) for name in names]),
            ("Families", [len({row["problem_family_id"] for row in splits[name]}) for name in names]),
            ("Human labels", [sum(row["label_source"] == "human" for row in splits[name]) for name in names]))] if names else []),
        "preparation_funnel": spec("Data collection and preparation funnel", "Stage", "Records (stage-specific unit)", [trace("Records",
            ["Datasets", "Pairs", "Validated", "Feature-complete", "Annotated", "Training-ready"],
            [len(catalog), len(rows), len(rows), sum(all(row[name] is not None for name in FEATURES) for row in rows),
             sum(map(len, labeled.values())), len(splits.get("train", []))])]),
    }


def render(root, specs, version):
    png_dir, json_dir = root / "visualizations", root / "visualization_json"
    png_dir.mkdir(exist_ok=True)
    json_dir.mkdir(exist_ok=True)
    result = {}
    for name, chart in specs.items():
        png, detail = png_dir / f"{name}.png", json_dir / f"{name}.json"
        if not chart["series"]:
            png.unlink(missing_ok=True)
            detail.unlink(missing_ok=True)
            result[name] = {"status": "unavailable", "reason": "Required observations or labels are unavailable."}
            continue
        fig, axis = plt.subplots(figsize=(10.5, 5.5), layout="constrained")
        plot = go.Figure()
        if chart["kind"] == "heatmap":
            data = chart["series"][0]
            matrix = np.array(data["z"], dtype=float)
            low, high = chart.get("color_range", (-1, 1))
            image = axis.imshow(matrix, cmap="RdBu_r", vmin=low, vmax=high)
            axis.set_xticks(range(len(data["x"])), data["x"], rotation=55, ha="right", fontsize=8)
            axis.set_yticks(range(len(data["y"])), data["y"], fontsize=8)
            fig.colorbar(image, ax=axis, label=chart.get("color_label", "Pearson r"))
            plot.add_heatmap(x=data["x"], y=data["y"], z=data["z"], zmin=low, zmax=high, colorscale="RdBu")
        else:
            categorical = all(isinstance(x, str) for item in chart["series"] for x in item["x"])
            labels = list(dict.fromkeys(x for item in chart["series"] for x in item["x"])) if categorical else []
            series_count = len(chart["series"])
            for index, item in enumerate(chart["series"]):
                x, y = item["x"], item["y"]
                tint = COLORS[index % len(COLORS)]
                if chart["kind"] == "scatter":
                    axis.scatter(x, y, label=item["name"], s=20, alpha=0.75, color=tint)
                    plot.add_scatter(**item, mode="markers")
                else:
                    if categorical:
                        width = 0.82 / series_count
                        positions = [labels.index(value) + width * (index - (series_count - 1) / 2) for value in x]
                    else:
                        positions = x
                        edges = item.get("bin_edges", [])
                        width = (edges[1] - edges[0]) * 0.9 if len(edges) > 1 else 0.8
                    axis.bar(positions, [np.nan if value is None else value for value in y], width=width,
                             label=item["name"], alpha=0.78, color=tint)
                    plot.add_bar(x=list(x), y=list(y), name=item["name"], marker_color=tint,
                                 **({"width": width} if not categorical else {}))
            if categorical:
                axis.set_xticks(range(len(labels)), labels, rotation=28, ha="right", fontsize=8)
            if series_count > 1:
                axis.legend(fontsize=8)
            axis.grid(axis="y", alpha=0.18)
            axis.set_axisbelow(True)
        axis.set(title=chart["title"], xlabel=chart["x_label"], ylabel=chart["y_label"])
        fig.text(0.99, 0.012, f"Source: ADAML DSPM workspace · {version}", ha="right", fontsize=8, color="#4b5563")
        fig.savefig(png, dpi=170)
        plt.close(fig)
        plot.update_layout(title=chart["title"], xaxis_title=chart["x_label"], yaxis_title=chart["y_label"], barmode="group")
        write_json(detail, {"version": version, "generated_at": utc(), "source": "ADAML DSPM workspace",
                            "observations": clean_json(chart), "plotly": json.loads(plot.to_json())})
        result[name] = {"status": "generated", "png": f"visualizations/{png.name}", "json": f"visualization_json/{detail.name}"}
    write_json(root / "visualizations.json", result)
    return result


def faculty_report(root, stats, quality, graph_status, problems, catalog, examples, manifest, history, schema):
    destination = root / "reports" / "DSPM_Data_Preparation_Report.html"
    destination.parent.mkdir(exist_ok=True)
    gallery = []
    for key, artifact in graph_status.items():
        name = escape(key.replace("_", " ").title())
        if artifact["status"] != "generated":
            gallery.append(f"<p>{name}: {escape(artifact['reason'])}</p>")
            continue
        encoded = base64.b64encode((root / artifact["png"]).read_bytes()).decode("ascii")
        gallery.append(f'<figure><img loading="lazy" alt="{name}" src="data:image/png;base64,{encoded}"><figcaption>{name} · <a href="../{artifact["png"]}">Open PNG</a> · <a href="../{artifact["json"]}">Plotly JSON</a></figcaption></figure>')
    compact = {
        "problems": {key: value.model_dump(mode="json") for key, value in problems.items()},
        "datasets": {key: value.model_dump(mode="json") for key, value in catalog.items()},
        "features": schema, "pairs": examples,
    }
    data = json.dumps(clean_json(compact), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    header = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ADAML DSPM Data Preparation Report</title>
<style>body{font:16px system-ui;color:#183047;background:#f5f7fa;max-width:1140px;margin:2rem auto;padding:0 1rem}section{background:white;padding:1.4rem;margin:1.25rem 0;border-radius:12px;border:1px solid #d9e2ec}h1{font-size:2.2rem}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef3f7;padding:1rem;font-size:.85rem}img{width:100%;height:auto}figure{margin:1.5rem 0}select{max-width:100%;padding:.4rem}a{color:#075985}li{margin:.35rem 0}</style>
<h1>DSPM Data Preparation Report</h1><p>ADAML · Faculty inspection</p>
<section><h2>1. Training dataset</h2><p>DSPM will estimate dataset suitability for a structured ML request. Independent annotations are needed to learn how evidence relates to suitability. This report covers data preparation only. The trained DSPM model is unavailable.</p>
<p>Structured templates preserve scenario families. Bounded public OpenML catalog requests provide dataset metadata; optional Kaggle results supplement it. Pair selection uses keyword overlap, task metadata, and seeded diversity.</p>
<p>Reviewers consider task, target, useful fields, quality, access and license. Scores use bands 0–24, 25–49, 50–74, 75–89 and 90–100. Conflicting human labels await review. Human-reviewed families are kept together across partitions to reduce leakage.</p>"""
    def block(value):
        return "<pre>" + escape(json.dumps(clean_json(value), ensure_ascii=False, indent=2)) + "</pre>"
    with (root / "processed/dspm_master_dataset.csv").open(encoding="utf-8-sig", newline="") as stream:
        preview = [{key: row[key] for key in ("pair_id", "problem_type", "dataset_id", "semantic_similarity", "label_source", "split")}
                   for row in islice(csv.DictReader(stream), 5)]
    sections = [
        header, block(stats), "<details><summary>Quality findings</summary>", block(quality),
        "</details><details><summary>Split status</summary>", block(manifest),
        '</details><details><summary>Master dataset preview</summary>', block(preview),
        '</details><p><a href="../processed/dspm_master_dataset.csv">Master CSV</a> · <a href="../annotations/annotation_template.csv">Annotation worksheet</a></p></section>',
        """<section><h2>2. Feature calculation inspector</h2><p>Cosine similarity divides the vectors’ dot product by both vector lengths. It measures whether the vectors point in a similar direction. Nomic uses search-query and search-document prefixes. Missing values remain blank in the CSV.</p><label>Problem–dataset pair <select id="pair"></select></label><pre id="inspect"></pre><p id="files"></p></section>
<section><h2>3. Visualization gallery</h2>""", "".join(gallery),
        """</section><section><h2>4. Baseline ranking inspector</h2><p>The baseline divides weighted evidence by the sum of applicable weights. Its scores are kept outside model inputs and review labels. Future explanations will reconcile model base value plus feature contributions with the raw score, and show any display clipping.</p><pre id="ranking"></pre></section>
<section><h2>5. Processing history</h2>""", block(history),
        """<p>Sources: <a href="https://docs.openml.org/ecosystem/Rest/">OpenML REST API</a> · <a href="https://ollama.com/library/nomic-embed-text">Nomic Embed Text</a>. Provider estimates can differ from local measurements. Sparse metadata and pending human annotations limit evaluation.</p></section>""",
        '<script id="corpus" type="application/json">', data, "</script>",
        """<script>
const data=JSON.parse(document.getElementById('corpus').textContent);
const select=document.getElementById('pair');
data.pairs.forEach((item,i)=>{const opt=document.createElement('option');opt.value=i;
opt.textContent=item.pair.problem_id+' · '+data.datasets[item.pair.dataset_id].metadata.name+' · '+item.pair.dataset_id;select.append(opt);});
function show(){
 const item=data.pairs[Number(select.value)];if(!item)return;
 const {pair,values,compatibility,calculation,baseline}=item;
 document.getElementById('inspect').textContent=JSON.stringify({problem:data.problems[pair.problem_id],dataset:data.datasets[pair.dataset_id],compatibility,values,calculation,formulas:data.features.columns},null,2);
 const link=document.createElement('a');link.href='../explanations/'+pair.pair_id+'/feature_explanation.json';link.textContent='Open complete feature evidence';
 document.getElementById('files').replaceChildren(link);
 const ranks=data.pairs.filter(row=>row.pair.problem_id===pair.problem_id).sort((a,b)=>(b.baseline.score??-1)-(a.baseline.score??-1)).map(row=>({dataset:row.pair.dataset_id,compatibility:row.compatibility.status,score:row.baseline.score}));
 document.getElementById('ranking').textContent=JSON.stringify({ranking:ranks,selected_candidate:baseline},null,2);
}
select.addEventListener('change',show);show();
</script></html>""",
    ]
    destination.write_text("\n".join(sections), encoding="utf-8")
    return destination
