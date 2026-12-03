# Ranking metrics

Rankings are evaluated separately for each problem. NDCG gives earlier positions more influence by dividing the annotated suitability at rank r by log2(r + 1). The total is divided by the best possible total at the same cutoff. ADAML uses the suitability score itself as the gain. It calculates cutoffs of three, five and six when enough candidates are reviewed.

Relevance means an annotated suitability of at least 75. Precision@5 is the relevant share in five recommendations. Recall@5 is the share of all relevant candidates found there. MRR averages the reciprocal rank of the first relevant candidate among groups with relevant records. Top-1 agreement accepts any candidate with the highest annotated score. Top-3 agreement compares candidate ID sets after deterministic tie-breaking. The report includes evaluated groups, skipped groups, and the counts used for each metric.
