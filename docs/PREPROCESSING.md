# Preprocessing and feature selection

The CSV loader supports comma, semicolon, tab and pipe delimiters with UTF-8, BOM-marked UTF-16 and Windows-1252 fallback. Records retain their source order. File, row, column and estimated memory limits reject oversized datasets. The profile limits correlation to the first 30 numeric columns and bounds its preview, category counts and visualization data.

The supervised pipeline never includes the target among inputs. Exact duplicate rows are removed by default before holdout splitting. Equal input fingerprints are kept together for holdout and cross-validation, even if exact duplicate removal is disabled. Classification uses stratification. Every fold learns preprocessing independently. The holdout is evaluated only after selection and final fitting.

- Numeric imputation supports mean, median, most frequent or constant zero.
- Categorical imputation supports most frequent or a constant marker. One-hot encoding bounds output to 32 categories per feature and tolerates unseen values. Explicit ordinal category orders map unseen values to -1.
- Numeric scaling supports automatic selection, standard, min-max, robust, and no scaling.
- Numeric outliers use 1.5 IQR fences. Clipping is optional and learned after imputation. Optional row removal applies only during supervised fits. It never filters holdout or prediction rows.
- Named `drop_columns` can exclude confirmed identifiers. Named `date_columns` generate year, month, day and weekday. Identifier, leakage and correlation findings are advisory.
- Empty and constant columns are removed within the fitted pipeline. A configurable variance threshold and optional supervised SelectKBest further reduce the encoded feature count. The feature report records retained, generated and removed columns.

Provide the same raw column schema for prediction, including fields used in explicit transformations. High-cardinality features are grouped by frequency. Date parsing uses UTC and treats invalid dates as missing.
