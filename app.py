import os
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="ML Model Serving API",
    description="DAM405 Assignment 2 - ML Model Service",
    version="1.0.0",
)

MODEL_PATH = os.path.join("models", "model.joblib")


# Pydantic schema for strict input validation
class IrisInput(BaseModel):
    sepal_length: float = Field(
        ..., gt=0, lt=10, description="Sepal length in cm"
    )
    sepal_width: float = Field(
        ..., gt=0, lt=10, description="Sepal width in cm"
    )
    petal_length: float = Field(
        ..., gt=0, lt=10, description="Petal length in cm"
    )
    petal_width: float = Field(
        ..., gt=0, lt=10, description="Petal width in cm"
    )


CLASS_NAMES = ["setosa", "versicolor", "virginica"]


# Load model safely on startup
@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    else:
        model = None


@app.get("/health")
def health_check():
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {"status": "healthy", "service": "iris-classifier", "version": "1.0.0"}


@app.post("/predict")
def predict(data: IrisInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not available")

    features = [
        [
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width,
        ]
    ]
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]

    return {
        "prediction_class": int(prediction),
        "label": CLASS_NAMES[prediction],
        "confidence": float(max(probabilities)),
    }