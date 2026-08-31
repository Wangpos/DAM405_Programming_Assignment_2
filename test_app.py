import pytest
from fastapi.testclient import TestClient
from app import app, load_model

client = TestClient(app)

@pytest.fixture(autouse=True)
def run_around_tests():
    load_model()

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_predict_endpoint_valid():
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "label" in response.json()

def test_predict_endpoint_invalid_input():
    # Negative values should trigger a 422 Unprocessable Entity error
    payload = {
        "sepal_length": -1.0,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422