# Standalone ADAML project

Extract the complete ZIP and open the generated_project folder in VS Code. Create a Python 3.11 environment and run `python -m pip install -r requirements.txt`.

- Run `python main.py evaluate` to view the original recorded evaluation.
- Run `python main.py predict --csv input.csv` with columns from models/model_metadata.json. Prediction requires the original fitted pipeline and supports models with out-of-sample prediction.
- Run `python main.py train --csv original.csv` to retrain with the exported configuration. Retraining writes to a separate directory. Check data/dataset_info.json for the dataset source, license and checksum.
- If deployment.py is included, run `python -m uvicorn deployment:app --host 127.0.0.1` and open http://127.0.0.1:8000/docs.

Only load the Joblib file from a trusted export you created. A checksum detects changes relative to the accompanying metadata. Use compatible pinned package versions. Missing dataset bytes do not prevent evaluation of saved metrics or prediction with your own input.
