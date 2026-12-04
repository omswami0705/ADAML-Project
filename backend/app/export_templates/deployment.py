"""Serve predictions from a trusted local export over loopback."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd

from main import predict

app = FastAPI(title="ADAML exported model")


class Input(BaseModel):
    rows: list[dict] = Field(min_length=1, max_length=1000)


@app.post("/predict")
def predict_rows(body: Input):
    try:
        return {"predictions": predict(pd.DataFrame(body.rows))}
    except (ValueError, TypeError) as error:
        raise HTTPException(422, str(error)) from None
