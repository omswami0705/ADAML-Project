# Corpus quality and split policy

The quality report counts duplicate requirements, catalog identifiers and pairs, possible dataset duplicate groups, missing and invalid features, constant columns, strong correlations, domain and task imbalance, score bins and annotation sources. A high correlation can arise from a shared source or derived fields. It provides an investigation cue.

Supervised CSVs are generated only when enough independently reviewed labels support separate grouped partitions. The allocator uses seed 42 by default. It keeps all requirements in a problem family together, aims for 70/15/15, and checks that no pair crosses a boundary. It excludes pending, weak, provisional and conflicting labels. The optional alternate test export also excludes known duplicate-dataset groups seen in training and validation. Name grouping remains a heuristic, so unknown duplicate relationships can persist.

No imputation, scaling, feature selection or model fitting takes place during preparation. The master CSV can be inspected before labels arrive. Absence of supervised CSVs is expected while review is pending.
