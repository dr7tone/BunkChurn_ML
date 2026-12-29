from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

model = None
encoder = None
feature_columns = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, encoder, feature_columns
    model = joblib.load("stacked_model.joblib")
    encoder = joblib.load("encoder.joblib")
    feature_columns = joblib.load("feature_columns.joblib")
    print("Модель, энкодер и список признаков загружены")
    yield
    model = encoder = feature_columns = None


app = FastAPI(title="Bank Churn Service", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index():
    return Path(__file__).with_name("index.html").read_text(encoding="utf-8")


class ChurnRequest(BaseModel):
    CreditScore: int
    Geography: str
    Gender: str
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


class ChurnResponse(BaseModel):
    prediction: int
    probability_churn: float
    threshold_used: float


THRESHOLD = 0.5


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "encoder_loaded": encoder is not None,
    }


@app.post("/predict", response_model=ChurnResponse)
def predict(request: ChurnRequest):
    if model is None or encoder is None or feature_columns is None:
        raise HTTPException(status_code=503, detail="Модель ещё не загружена")

    row = pd.DataFrame([request.model_dump()])

    object_cols = row.select_dtypes(include='object').columns
    cols_to_encode = [c for c in object_cols if c in encoder.cols]
    if cols_to_encode:
        encoded = encoder.transform(row[cols_to_encode])
        row = pd.concat([
            row.drop(columns=cols_to_encode).reset_index(drop=True),
            encoded.reset_index(drop=True)
        ], axis=1)

    missing = [c for c in feature_columns if c not in row.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Не хватает признаков: {missing}")

    row = row[feature_columns]
    try:
        proba = float(model.predict_proba(row)[0, 1])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ошибка предсказания: {e}")

    prediction = int(proba >= THRESHOLD)
    return ChurnResponse(
        prediction=prediction,
        probability_churn=round(proba, 4),
        threshold_used=THRESHOLD,
    )
    
