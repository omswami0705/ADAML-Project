# Local deployment

Include the local prediction API option and install the exported requirements. Run python -m uvicorn deployment:app --host 127.0.0.1. POST a rows array to /predict. The request accepts at most 1000 rows.
