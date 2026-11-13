import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

import app.api.main as api_main
from app.api.main import app

client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_prediction_endpoint():
    review = "This product is excellent. I really love it!"

    response = client.post("/predict", json={"review": review})

    assert response.status_code == 200

    data = response.json()

    assert data["id"] > 0
    assert data["review"] == review
    assert data["sentiment"] in ["positive", "negative"]
    assert 0 <= data["confidence"] <= 1
    assert data["created_at"] is not None


def test_prediction_empty_review():
    response = client.post("/predict", json={"review": ""})

    assert response.status_code == 422


def test_prediction_history():
    response = client.get("/predictions")

    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_prediction_statistics():
    response = client.get("/statistics")

    assert response.status_code == 200

    data = response.json()

    assert "total_predictions" in data
    assert "positive_predictions" in data
    assert "negative_predictions" in data
    assert "average_confidence" in data


def test_delete_prediction():
    create_response = client.post(
        "/predict", json={"review": "Temporary review for deletion testing."}
    )

    assert create_response.status_code == 200

    prediction_id = create_response.json()["id"]

    delete_response = client.delete(f"/predictions/{prediction_id}")

    assert delete_response.status_code == 200
    assert delete_response.json()["deleted_id"] == prediction_id

    history_response = client.get("/predictions")

    remaining_ids = [item["id"] for item in history_response.json()]

    assert prediction_id not in remaining_ids


def test_delete_nonexistent_prediction():
    response = client.delete("/predictions/999999999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Prediction not found"


def test_prediction_database_failure(monkeypatch):

    def mock_create_prediction(**kwargs):
        raise SQLAlchemyError("Simulated database failure")

    monkeypatch.setattr(api_main, "create_prediction", mock_create_prediction)

    response = client.post("/predict", json={"review": "This product is excellent!"})

    assert response.status_code == 500

    assert response.json()["detail"] == ("Database operation failed.")


def test_prediction_whitespace_review():
    response = client.post("/predict", json={"review": "   "})

    assert response.status_code == 400

    assert response.json()["detail"] == ("Review cannot be empty.")


def test_prediction_history_limit_too_high():
    response = client.get("/predictions?limit=101")

    assert response.status_code == 422


def test_prediction_history_negative_offset():
    response = client.get("/predictions?offset=-1")

    assert response.status_code == 422
