# DSPM data collection

Structured scenario templates vary reviewed outcomes within 20 related problem families spanning binary classification, multiclass classification, regression and clustering. They carry a pending review status. No LLM writes problems in the default workflow.

The collector reuses ADAML's [OpenML and Kaggle provider adapters](DATASET_PROVIDERS.md). It reads a bounded OpenML catalog sample, applies tabular format and shape checks, and enriches a configurable subset with details and feature lists. Kaggle contributes only when authentication and access permit. The collector requests metadata only.

Each field records its provider, timestamp, source field and availability status. Provider-reported values are catalog observations. Derived rates and support flags are estimates. Raw profile fields such as duplicates are unavailable unless the source provides them. Discovery can underrepresent sparsely described domains and newer records.

Candidate pairing uses bounded lexical and task evidence to sample a mixture of matches, partial matches and challenging or unrelated examples. Candidate categories support coverage and remain independent of annotations. Exact provider identities are unique within the catalog. Conservative name groups prevent likely duplicates inside one problem and inform the optional dataset-disjoint split.
