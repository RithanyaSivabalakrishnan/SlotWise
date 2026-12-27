"""
Integration and validation tests for FastAPI endpoints.
"""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import app, ml_state
from ml.config import FINAL_DATASET_FILE, MODEL_FEATURES


@pytest.fixture(scope="module")
def client():
    """Create test client with active lifespan context."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def valid_slot_payload():
    from ml.training.train import engineer_within_order_features
    df = pd.read_parquet(FINAL_DATASET_FILE)
    df = engineer_within_order_features(df[df["split"] == "train"].copy())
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
    assert data["feature_count"] == 33
    assert "test_metrics" in data
    assert "choice_set_metrics" in data["test_metrics"]
    assert "synthetic_data_limitation" in data


def test_test_metrics_endpoint(client):
    """GET /v1/test-metrics should return frozen test evaluation metrics dictionary."""
    resp = client.get("/v1/test-metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert "choice_set_metrics" in data
    assert "row_level_metrics" in data
    assert "top1_accuracy" in data["choice_set_metrics"]


def test_experimentation_data_endpoint(client):
    """GET /v1/experimentation-data should return the tuning and pricing results."""
    resp = client.get("/v1/experimentation-data")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["hyperparameter_tuning"]["trials"]) == data["hyperparameter_tuning"]["n_trials"]
    assert {"flat", "rule_based", "model_based"} <= set(data["pricing_simulation"]["test_period"])


def test_dashboard_endpoint(client):
    """GET / should serve the HTML operations dashboard with live metrics elements."""
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "SlotWise" in resp.text
    assert "Operations Console" in resp.text
    assert "metric-top1-val" in resp.text
    assert "metric-roc-val" in resp.text
    assert "loadModelInfo" in resp.text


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


def test_predict_slot_utilization_auto_normalized(client, valid_slot_payload):
    """
    POST /v1/predict-slot with utilization provided as a percentage (e.g., 85.0 instead of 0.85)
    should be auto-divided by 100 rather than rejected with 422.
    """
    pct_payload = dict(valid_slot_payload)
    pct_payload["slot_utilization_before_booking"] = 85.0

    resp = client.post("/v1/predict-slot", json=pct_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "p_booked" in data
    assert 0.0 <= data["p_booked"] <= 1.0


def test_recommend_price_scenario_variance(client, valid_slot_payload):
    """
    POST /v1/recommend-price should respond with different recommended prices
    for high-demand peak conditions vs slack off-peak conditions.
    """
    congested = dict(valid_slot_payload)
    congested["is_peak_slot"] = 1
    congested["weather_condition"] = "Stormy"
    congested["slot_utilization_before_booking"] = 0.85

    slack = dict(valid_slot_payload)
    slack["is_peak_slot"] = 0
    slack["weather_condition"] = "Clear"
    slack["slot_utilization_before_booking"] = 0.20

    resp_c = client.post("/v1/recommend-price", json={"slot": congested})
    resp_s = client.post("/v1/recommend-price", json={"slot": slack})

    assert resp_c.status_code == 200
    assert resp_s.status_code == 200
    price_c = resp_c.json()["recommended_price"]
    price_s = resp_s.json()["recommended_price"]
    assert price_c != price_s
    assert price_c > price_s


def test_validation_error_structured_detail(client, valid_slot_payload):
    """POST /v1/predict-slot with negative cost returns 422 with structured detail."""
    bad_payload = dict(valid_slot_payload)
    bad_payload["base_shipping_cost"] = -10.0

    resp = client.post("/v1/predict-slot", json=bad_payload)
    assert resp.status_code == 422
    data = resp.json()
    assert "detail" in data
    assert isinstance(data["detail"], list)
    assert any("base_shipping_cost" in str(err.get("loc", [])) for err in data["detail"])


def test_static_mount_accessible(client):
    """GET /static/index.html should be served via mounted static directory."""
    resp = client.get("/static/index.html")
    assert resp.status_code == 200
    assert "SlotWise" in resp.text


def test_ensure_artifacts_loaded_resilience():
    """Verify ensure_artifacts_loaded loads model pipeline even if ml_state was empty."""
    from api.app import ensure_artifacts_loaded, ml_state
    ensure_artifacts_loaded()
    assert ml_state["pipeline"] is not None
    assert ml_state["recommender"] is not None


def test_presets_end_to_end(client):
    """Verify all 3 dashboard presets run successfully against predict and recommend endpoints."""
    presets = {
        "peak": {
            "slot_price": 264.48, "base_shipping_cost": 248.0, "slot_start_hour": 18,
            "slot_end_hour": 20, "is_peak_slot": 1, "lead_time_hours": 32.0,
            "distance_km": 10.6, "slot_utilization_before_booking": 0.385, "slot_capacity": 115,
            "customer_region": "East", "weather_condition": "Hot", "shipping_mode": "Express",
            "carrier": "blue dart", "base_slot_price": 256.48, "price_per_km": 24.95,
        },
        "offpeak": {
            "slot_price": 155.0, "base_shipping_cost": 160.0, "slot_start_hour": 10,
            "slot_end_hour": 14, "is_peak_slot": 0, "lead_time_hours": 48.0,
            "distance_km": 15.2, "slot_utilization_before_booking": 0.22, "slot_capacity": 120,
            "customer_region": "Central", "weather_condition": "Clear", "shipping_mode": "Standard",
            "carrier": "delhivery", "base_slot_price": 172.16, "price_per_km": 10.20,
        },
        "weather": {
            "slot_price": 210.0, "base_shipping_cost": 180.0, "slot_start_hour": 19,
            "slot_end_hour": 21, "is_peak_slot": 1, "lead_time_hours": 24.0,
            "distance_km": 22.5, "slot_utilization_before_booking": 0.78, "slot_capacity": 90,
            "customer_region": "North", "weather_condition": "Stormy", "shipping_mode": "Express",
            "carrier": "amazon logistics", "base_slot_price": 198.0, "price_per_km": 9.33,
        },
    }

    for name, payload in presets.items():
        res_p = client.post("/v1/predict-slot", json=payload)
        assert res_p.status_code == 200, f"Preset {name} prediction failed: {res_p.text}"
        assert 0.0 <= res_p.json()["p_booked"] <= 1.0

        res_r = client.post("/v1/recommend-price", json={"slot": payload})
        assert res_r.status_code == 200, f"Preset {name} recommendation failed: {res_r.text}"
        assert res_r.json()["recommended_price"] > 0


def test_health_fails_when_model_is_missing(monkeypatch):
    """A service without its model must not report ok."""
    monkeypatch.setitem(ml_state, "pipeline", None)
    monkeypatch.setitem(ml_state, "recommender", None)
    monkeypatch.setattr("api.app.MODEL_PIPELINE_FILE", Path("missing.joblib"))
    assert TestClient(app).get("/health").status_code == 503


def test_unexpected_errors_are_not_shown_to_callers(monkeypatch, valid_slot_payload):
    """Callers get a general message; the details stay in the server log."""
    class BrokenModel:
        def predict_proba(self, rows):
            raise RuntimeError("secret path /srv/model.joblib")

    monkeypatch.setitem(ml_state, "pipeline", BrokenModel())
    resp = TestClient(app, raise_server_exceptions=False).post("/v1/predict-slot", json=valid_slot_payload)
    assert resp.status_code == 500
    assert "secret" not in resp.text


def test_other_websites_cannot_read_the_api(client):
    """The dashboard is served by the API itself, so no other site needs access."""
    resp = client.get("/v1/model-info", headers={"Origin": "https://example.com"})
    assert "access-control-allow-origin" not in resp.headers
