# Dataset Suitability Prediction Model

DSPM will be an independently trained regression model returning an estimated suitability score from 0 to 100. The score estimates dataset fit for the request. Training performance is evaluated separately.

Candidate features include semantic similarity from Nomic embeddings, problem type and target compatibility, feature and domain relevance, row count, missing and duplicate percentages, class balance, and hardware fit. Collect human-rated requirement–dataset pairs. Split by requirement and dataset families to reduce leakage. Compare Random Forest Regressor and XGBoost Regressor against a documented ranking baseline. Track MAE and RMSE for score error and NDCG@5 for candidate ordering across requests.

The reserved module is `backend/app/dspm`. The Dataset Agent's candidate contract accepts an optional bounded score, which remains absent until a trained artifact is available. Dataset discovery can recommend five or six valid candidates when inventory permits.
