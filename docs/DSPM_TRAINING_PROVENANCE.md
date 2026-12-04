# DSPM training provenance

The local registry has no default activation pointer. The saved telecom run explicitly used experimental XGBoost model 285b6d57-685b-49ef-8160-378558023ee6. Its recorded creation time is 2026-12-03 19:32:25 UTC. The registry permits activation only for reviewed artifacts. No activation record was found for this version.

## Source and labels

The model used dataset version dspm-a246bbc62cdd, recorded in the training run ac256b68-d07f-4d24-b975-f2a94e327cfc. The source file is workspace/dspm/processed/dspm_master_dataset.csv, SHA-256 a246bbc62cddead8e7f183b74d8ecca065a2613c3bf249aa869b9855d3b21012. Its version matches the retained manifest and the trained artifact. The exact feature and target partitions can be reconstructed with the version-checked loader. The original fit did not write a separate immutable CSV for each proxy partition.

The trainer used 700 training, 150 validation, and 150 test rows from 100 problems, 20 families and 174 paired OpenML datasets. The trainer assigned the deterministic Phase 4 rule baseline score to suitability_score at load time. All 700 training targets were weak proxy values. The current annotation records remain pending because the loader does not write those proxy values back as reviewer judgments. Future human test labels represent independent judgments. The evaluation protocol excludes original training/validation families and duplicate dataset groups before assessing the frozen model.

## Training and evaluation

The original implementation is backend/app/dspm/model_training.py, introduced by Git commit c8fa677, with model_cli.py and model_data.py handling invocation and training data. Training used rule-proxy mode, seed 42, 2 native threads, 8 Optuna trials, 3 group folds and a 120-second optimization budget. Validation NDCG@5 selected XGBoost from the trained Random Forest and XGBoost candidates. Validation RMSE was 0.2683 for XGBoost and 0.4585 for Random Forest. The held-out proxy test yielded MAE 0.06072, RMSE 0.10119, R² 0.999945, Spearman 0.999148, NDCG@5 0.999989, Precision@5 0.160 and Recall@5 1.000. The audit recorded no family, problem or pair overlap. It did not verify dataset-disjoint proxy evaluation.

The 15 original features cover semantic similarity, task/target/feature/domain match, row and column counts, missing values, duplicates, class balance, hardware compatibility, size, metadata completeness, download availability and license availability. The recorded input schema includes 15 corresponding missingness indicators. The fitted CPU histogram XGBoost estimator used 120 trees, depth 4, learning rate 0.1877423, minimum child weight 6, subsample 0.9212965, column sample 0.9757996, alpha 0.5979000 and lambda 2.7890604. Its measured training-job duration was 7.563 seconds.

The verified fitted artifact is workspace/dspm/models/285b6d57-685b-49ef-8160-378558023ee6/best_model.joblib, SHA-256 673b6bab93db59c4d56f8c04ef3aa89bbd99e3906b616eeb791b92ee07f140b4. Full hyperparameters are in model_metadata.json. Developer Console → DSPM inspector shows the recorded model, partition preview, feature distribution and a chart of the reconstructed training labels. The chart counts 392 / 10 / 56 / 93 / 149 training rows in the 30s through 70s, respectively.

Proxy agreement measures reproduction of the rule score. Human suitability accuracy and generalization remain unverified.
