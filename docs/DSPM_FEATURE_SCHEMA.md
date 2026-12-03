# DSPM feature schema 1.0

Feature vectors include ordered names, values, a parallel missing mask, and provenance. Null means a feature was unavailable. Values are individual inputs for a future model. The shortlist uses observed evidence and is labeled preliminary rule-based filtering.

| Order | Feature | Type and derivation |
| ---: | --- | --- |
| 1 | semantic_similarity | Reserved float; always null until an embedding service exists |
| 2 | problem_type_match | 0 or 1 from requested task and reported support |
| 3 | target_match | 0 or 1 by normalized target tokens |
| 4 | feature_overlap | Fraction in [0, 1] of requested feature tokens present |
| 5 | domain_match | 0 or 1 from known domain token overlap |
| 6 | row_count | Nonnegative count |
| 7 | column_count | Nonnegative count |
| 8 | missing_value_ratio | Missing cells divided by total cells |
| 9 | duplicate_ratio | Duplicate record fraction |
| 10 | class_balance_score | Smallest class count divided by the largest, when known |
| 11 | hardware_compatibility | 0 or 1 against configured byte and shape limits |
| 12 | dataset_size_mb | Nonnegative file size in MiB |
| 13 | metadata_completeness | Fraction of eight catalog fields available |
| 14 | download_availability | 0 or 1 from available evidence |
| 15 | license_availability | 0 or 1 based on presence of license metadata |

Available ratio fields range from zero to one. Counts and byte estimates can be provider-reported or measured by local profiling. The schema reserves an embedding interface for a later phase.
