# Dataset providers

## OpenML

OpenML is enabled by default and does not require credentials for public operations. The adapter uses the official JSON REST API at `https://api.openml.org/api/v1/json`. It searches by dataset name, uses a bounded keyword scan of the catalog as a fallback, and enriches candidates with descriptions, targets, license and available feature metadata. Quality fields supplied by the provider remain labeled as reported values. Standard dense numeric and nominal ARFF downloads can be converted into CSV using SciPy. Sparse or otherwise unsupported ARFF representations can fail conversion.

A catalog search is bounded and may miss datasets outside the sampled records. More complete catalog indexing is future work. Public documentation is available at [OpenML REST API](https://docs.openml.org/ecosystem/Rest/).

## Kaggle

Kaggle is optional. It uses the public dataset API for search and file listing, and authorized download for the chosen dataset. Configure credentials through one supported mechanism:

- Set `KAGGLE_API_TOKEN` in the process environment, or use the Kaggle `access_token` file.
- Set both `KAGGLE_USERNAME` and `KAGGLE_KEY`, or use the legacy `kaggle.json` file.

Credential files are read from `KAGGLE_CONFIG_DIR` if set, otherwise from `~/.kaggle`. Keep them outside the repository. Missing or rejected credentials appear as provider failures while OpenML remains available. Kaggle access, terms, and download availability depend on the dataset and account. See the [official Kaggle dataset reference](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md).

## Metadata and compatibility

Normalized metadata includes provider identity, source URL, license, format, dimensions, file size, target, feature names and types, missing and duplicate percentages, class statistics, task support, availability and provenance. Fields without evidence remain null or empty. Local observations take precedence after acquisition. The original provider metadata is retained in the acquisition source record.

Hard rejections cover known unsupported formats, unavailable data, and explicit size or row violations. Missing metadata, domain uncertainty, differing targets, and unknown licenses are surfaced for review. Deduplication uses repeated provider IDs, canonical URLs, or cross-provider matching names with corroborating dimensions and feature lists. Different versions are retained when equivalence cannot be established.

## Discovery diagnostics

OpenML requests use the canonical https://www.openml.org/api/v1/json REST host. ADAML tries exact dataset-name filters and searches a bounded metadata catalog. Catalog pages and the next offset are stored in the existing dataset SQLite cache. The first search does not download whole datasets. The user must select a candidate before acquisition.

Kaggle public catalog requests first use configured credentials if available, or anonymous access if none are configured. If an endpoint requires credentials, generate an API token in Kaggle account settings and configure KAGGLE_API_TOKEN in the environment that starts ADAML, or store it in ~/.kaggle/access_token. KAGGLE_CONFIG_DIR can point to a different directory. For legacy keys use KAGGLE_USERNAME and KAGGLE_KEY, or kaggle.json in the configured directory. Restart ADAML after configuration changes. Credential values are omitted from request evidence.

Dataset discovery uses concise task keywords, domain expansion and optionally short query hints from the existing requirements model. Available Nomic embeddings can prioritize plausible results before the existing DSPM ranking. Unknown provider metadata is kept separate from definitive incompatibility. Provider request failures, empty responses, and filtering outcomes are listed in Dataset Evaluation. Public provider coverage and metadata quality vary. Try an alternate term or upload a verified CSV when the shortlist is incomplete.
