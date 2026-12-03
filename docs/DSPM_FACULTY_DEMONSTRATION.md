# Faculty demonstration

Open `workspace/dspm/reports/DSPM_Data_Preparation_Report.html` in a browser. The inspection page embeds its chart images and data locally and requires no server. Keep the workspace layout to follow links to preparation artifacts.

1. Start with the corpus counts, master preview and quality report.
2. Select a pair to inspect the stated problem, source metadata, match inputs, cosine similarity, and the 15 numerical values.
3. Show the candidate ranking and the selected candidate's baseline rule contributions. The trained DSPM system is future work.
4. Open an individual image or its Plotly JSON from the gallery. Check the availability reason for charts that require human labels.
5. Use the processing history and trace reference to show measured stage durations and artifact generation.

The running ADAML backend also exposes read-only inspection under `/api/dspm`. Its OpenAPI page lists statistics, quality, preview, schema, pairs and evidence, visualization status, baseline ranking and preparation status.

## Model inspector

Run the Phase 5 `demo` command with a model ID to save real provider and prediction traces, evaluation graphs and the local training report. Open `workspace/dspm/reports/DSPM_Model_Training_and_Explainability_Report.html` to explore the completed run. With FastAPI running, `http://127.0.0.1:8765/api/dspm/inspector` also exposes a live requirements form.

Show the model version, evaluation source and grouped split checks first. Next compare the validation scores, then select a recommendation and trace its inputs through preprocessing and TreeSHAP. For experimental models, explain what supplied the proxy target before discussing any metrics.
