from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

DEPLOYMENT_DIR = Path(__file__).resolve().parent.parent / "deployment"

MODEL_PATH = DEPLOYMENT_DIR / "fraud_model.joblib"
CALIBRATOR_PATH = DEPLOYMENT_DIR / "fraud_calibrator.joblib"
NUMERIC_IMPUTER_PATH = DEPLOYMENT_DIR / "fraud_numeric_imputer.joblib"
METADATA_PATH = DEPLOYMENT_DIR / "deployment_metadata.json"

fraud_model = joblib.load(MODEL_PATH)
fraud_calibrator = joblib.load(CALIBRATOR_PATH)

with open(METADATA_PATH, "r") as f:
    deployment_metadata = json.load(f)

model_family = deployment_metadata["final_model_family"]
model_name = deployment_metadata["final_model_name"]
selected_threshold = float(deployment_metadata["selected_threshold"])

feature_columns = deployment_metadata["feature_columns"]
numeric_columns = deployment_metadata["numeric_columns"]
categorical_columns = deployment_metadata["categorical_columns"]

if model_family in ["HistGradientBoosting", "XGBoost"]:
    numeric_imputer = joblib.load(NUMERIC_IMPUTER_PATH)
else:
    numeric_imputer = None

app = FastAPI(
    title="IEEE-CIS Fraud Detection API",
    description="Fraud-risk scoring API for transaction-level predictions.",
    version="1.0.0"
)


class FraudPredictionRequest(BaseModel):
    features: dict = Field(
        ...,
        description="Dictionary of feature names and values for one transaction."
    )


class FraudBatchPredictionRequest(BaseModel):
    records: list[dict] = Field(
        ...,
        description="List of dictionaries, each containing feature names and values for one transaction."
    )


class FraudPredictionResponse(BaseModel):
    fraud_probability_raw: float
    fraud_probability_calibrated: float
    fraud_prediction: int
    risk_band: str
    threshold: float


class FraudBatchPredictionResponse(BaseModel):
    predictions: list[FraudPredictionResponse]


def make_json_safe(value):
    if pd.isna(value):
        return None

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, (np.floating, float)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)

    if isinstance(value, (np.integer, int)):
        return int(value)

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    return value


def create_prediction_response(input_df: pd.DataFrame) -> list[dict]:
    missing_features = [
        col for col in feature_columns
        if col not in input_df.columns
    ]

    if missing_features:
        raise ValueError(f"Missing required features: {missing_features}")

    X_input = input_df[feature_columns].copy()

    if model_family in ["HistGradientBoosting", "XGBoost"]:
        X_numeric = input_df[numeric_columns].copy()
        X_numeric_imp = pd.DataFrame(
            numeric_imputer.transform(X_numeric),
            columns=numeric_columns,
            index=X_numeric.index
        )
        raw_scores = fraud_model.predict_proba(X_numeric_imp)[:, 1]

    elif model_family == "CatBoost":
        raw_scores = fraud_model.predict_proba(X_input)[:, 1]

    else:
        raise ValueError(f"Unsupported model family: {model_family}")

    calibrated_scores = fraud_calibrator.predict(raw_scores)
    fraud_predictions = (calibrated_scores >= selected_threshold).astype(int)

    risk_bands = np.where(
        calibrated_scores >= selected_threshold,
        "high_risk",
        np.where(
            calibrated_scores >= selected_threshold / 2,
            "medium_risk",
            "low_risk"
        )
    )

    responses = []
    for raw_score, calibrated_score, prediction, risk_band in zip(
        raw_scores,
        calibrated_scores,
        fraud_predictions,
        risk_bands
    ):
        responses.append({
            "fraud_probability_raw": float(raw_score),
            "fraud_probability_calibrated": float(calibrated_score),
            "fraud_prediction": int(prediction),
            "risk_band": str(risk_band),
            "threshold": selected_threshold
        })

    return responses


@app.get("/")
def root():
    return {
        "service": "IEEE-CIS Fraud Detection API",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_name": model_name,
        "model_family": model_family
    }


@app.get("/model-info")
def model_info():
    return {
        "model_name": model_name,
        "model_family": model_family,
        "selected_threshold": selected_threshold,
        "n_features": len(feature_columns),
        "n_numeric_features": len(numeric_columns),
        "n_categorical_features": len(categorical_columns),
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns
    }


@app.post("/predict", response_model=FraudPredictionResponse)
def predict_transaction(request: FraudPredictionRequest):
    try:
        input_df = pd.DataFrame([request.features])
        response = create_prediction_response(input_df)
        return response[0]

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post("/predict-batch", response_model=FraudBatchPredictionResponse)
def predict_transactions(request: FraudBatchPredictionRequest):
    try:
        if not request.records:
            raise ValueError("At least one transaction record is required.")

        input_df = pd.DataFrame(request.records)
        responses = create_prediction_response(input_df)
        return {"predictions": responses}

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
