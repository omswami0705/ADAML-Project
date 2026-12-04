# Independent DSPM review

Assign annotation_batch_01.csv through annotation_batch_04.csv under workspace/dspm/annotations to reviewer-01 through reviewer-04 respectively. Distribute only these blinded batches. Keep model predictions, rule scores and other reviewers' answers outside the review.

For each pair, check the task, target, feature relevance, coverage and usability. Score excellent 90–100, highly suitable 75–89, moderately suitable 50–74, weak 25–49 and unsuitable 0–24. Add an explanation, enter your reviewer ID and set review_status to reviewed. Confidence is optional on a 0–1 scale. Leave unresolved rows blank. Preserve pair IDs and return UTF-8 CSVs.

Import each completed file with `python -m backend.app.dspm import-annotations --annotation-file <completed.csv> --source human`. Then run `python -m backend.tests.review_status`. Keep independent evaluation labels out of tuning and model selection. The software gate is 15 reviewed pairs across five families with at least three rows per partition. The team target is 190 unique pairs plus ten repeated reviews. Check overlaps against the proxy training corpus before claiming out-of-sample evaluation.
