# DSPM preparation

DSPM is a future model for dataset suitability. Phase 4 prepares real catalog evidence, independent annotation worksheets, and inspectable numerical inputs. The corpus contains one row per structured problem and candidate dataset pair. A rule baseline accompanies evidence for academic comparison. Model training, evaluation and model-derived explanation are outside this phase.

Run `python -m backend.app.dspm prepare` in the project's Python environment. Stages are `problems`, `collect`, `pairs`, `embeddings`, `features`, `annotations`, `build`, `charts`, and `report`. They can also run individually in order. The assessment corpus, generated graphs and embedding cache stay in `workspace/dspm`.

`processed/dspm_master_dataset.csv` includes IDs, 15 features, missing indicators, label provenance and split membership. Use the feature manifest to select inputs. IDs, task and domain labels, candidate categories, annotation metadata and baseline scores are outside the feature whitelist. Blank labels are pending.
