# DSPM explainability

Every pair directory includes original inputs, ordered values, the formula and inputs for each feature, provenance, and a view combining that evidence with compatibility and the labeled rule baseline. Review the [feature schema](DSPM_FEATURE_SCHEMA.md) for formulas and ranges.

The local Nomic retrieval model embeds problem text as a search query and dataset text as a search document. Text includes names, descriptions, target information and feature lists where available. Separate component embeddings are cached too. Cosine similarity divides the dot product by the length of each vector so direction matters more than vector size. A value of one means the vectors point in the same direction. It measures text similarity and does not establish practical dataset suitability. Run `prepare --technical` or `features --technical` to include up to eight vector values per inspected embedding.

[Nomic model card and retrieval prefix definitions](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5#task-instruction-prefixes)

The baseline assigns explicit weights to available signals and normalizes by the sum of those weights. Semantic cosine is first mapped from −1–1 to 0–1. Each included contribution equals its normalized value times its share of the available weight, expressed in points out of 100. Baseline scores stay separate from features and annotation labels.

Baseline version 1.0 weights task and target match at 3 each. Semantic similarity, feature overlap and hardware compatibility each receive 2. Domain match, metadata completeness, download availability and license presence each receive 1. The evidence report shows the arithmetic for the selected pair.

For later TreeExplainer integration, the prediction contract records the model identity, feature schema, input values, base value, individual contributions, raw prediction and displayed score. It checks that base value plus contributions reconstructs the raw output, and documents clipping separately. Local and global attributions, waterfall charts, sensitivity and error analysis require a trained model. Correlations and future attribution values do not establish causality.
