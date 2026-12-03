# DSPM visualizations

The `charts` stage writes Matplotlib PNGs under `workspace/dspm/visualizations` and Plotly-ready JSON under `workspace/dspm/visualization_json`. Both use the same observed series, including shared histogram bin counts. JSON carries version, generation time and data source.

The gallery covers task, domain, provider, annotation source, missing features, correlations, semantic similarity, size, candidate comparison, baseline, and the preparation funnel. Suitability histograms and the two suitability scatter plots need annotations. The split chart needs independently reviewed partitions. Unavailable graphs are marked in the manifest and the report. Feature correlations describe associations and should not be interpreted as model importance.
