"""
Integration and validation tests for FastAPI endpoints using TestClient.
"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import app
from ml.config import FINAL_DATASET_FILE, MODEL_FEATURES


@pytest.fixture(scope="module")
def client():
    """Create test client with active lifespan context."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def valid_slot_payload():
    df = pd.read_parquet(FINAL_DATASET_FILE)
    return df[MODEL_FEATURES].iloc[0].to_dict()


def test_health_endpoint(client):
    """GET /health should return 200 and status ok."""
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "SlotWise" in data["service"]


def test_model_info_endpoint(client):
    """GET /v1/model-info should return model version, feature list, and test metrics."""
    resp = client.get("/v1/model-info")
    assert resp.status_code == 200
    data = resp.json()
    assert "model_version" in data
    assert data["feature_count"] == 27
    assert "test_metrics" in data
    assert "synthetic_data_limitation" in data


def test_dashboard_endpoint(client):
    """GET / should serve the HTML operations dashboard."""
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "SlotWise" in resp.text
    assert "Operations Console" in resp.text


def test_predict_slot_valid_input(client, valid_slot_payload):
    """POST /v1/predict-slot with valid payload should return p_booked in [0, 1]."""
    resp = client.post("/v1/predict-slot", json=valid_slot_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "p_booked" in data
    assert 0.0 <= data["p_booked"] <= 1.0
    assert "model_version" in data


def test_predict_slot_graceful_window(client, valid_slot_payload):
    """POST /v1/predict-slot with slot_end_hour <= slot_start_hour is now auto-corrected.
    Schema clamps end_hour to start+2 instead of rejecting with 422.
    """
    bad_payload = dict(valid_slot_payload)
    bad_payload["slot_start_hour"] = 18
    bad_payload["slot_end_hour"] = 16  # end <= start: auto-clamped to 20

    resp = client.post("/v1/predict-slot", json=bad_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "p_booked" in data
    assert 0.0 <= data["p_booked"] <= 1.0


def test_predict_slot_invalid_category(client, valid_slot_payload):
    """POST /v1/predict-slot with unknown categorical enum should return 422."""
    bad_payload = dict(valid_slot_payload)
    bad_payload["customer_region"] = "MarsColony"  # Invalid region

    resp = client.post("/v1/predict-slot", json=bad_payload)
    assert resp.status_code == 422


def test_recommend_price_valid_input(client, valid_slot_payload):
    """POST /v1/recommend-price should return recommended price, bounds, and curve."""
    request_data = {
        "slot": valid_slot_payload,
        "min_price_multiplier": 0.5,
        "max_price_multiplier": 2.5,
        "n_steps": 10,
    }
    resp = client.post("/v1/recommend-price", json=request_data)
    assert resp.status_code == 200
    data = resp.json()
    assert "recommended_price" in data
    assert data["recommended_price"] > 0
    assert 0.0 <= data["recommended_probability"] <= 1.0
    assert len(data["candidate_curve"]) >= 10
    assert "policy_explanation" in data
