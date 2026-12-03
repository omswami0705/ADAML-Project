# Labeling guidelines · rubric 1.0

Open a batch under `workspace/dspm/annotations`. Read the stated problem and available metadata, and consult the source URL where practical. Consider task relevance, target, available inputs, quality, scale, access and license. Unknown information deserves uncertainty rather than an invented fact. Use a reviewer ID and explain the evidence for your score in your own words. Record `reviewed` for finalized human labels. Leave unfinished rows blank.

| Range | Meaning |
| --- | --- |
| 90–100 | Excellent fit with strong evidence and few practical gaps |
| 75–89 | Highly suitable with manageable limitations |
| 50–74 | Moderately suitable and likely to need substantial adaptation |
| 25–49 | Weak fit with major missing evidence or practical limitations |
| 0–24 | Unsuitable for this requirement |

Work independently before comparing reviews. The worksheets omit baseline scores and computed features. The four batches include repeat assignments for agreement measurement. Import completed files with `python -m backend.app.dspm import-annotations --annotation-file path/to/batch.csv`. Run `build`, `charts`, and `report` afterward. The importer checks bounds, explicit status, evidence text, valid IDs, reviewer duplicates and source provenance. Multiple human reviews are averaged unless they differ by more than 25 points. Such cases remain pending until adjudicated. Agreement is summarized as the mean absolute gap in points between independent reviewer pairs.

Provisional labels may be imported with `--source provisional` and the approved `qwen3:1.7b` model identifier. Weak labels must identify their rule version and use `--source weak`. Neither source qualifies as independent supervised evaluation evidence.
