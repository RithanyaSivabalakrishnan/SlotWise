"""
Smoke test exercising the SlotWise application end-to-end without external dependencies.
"""

from api.app import app
from tests.client_adapter import LocalSyncClient


def test_smoke_end_to_end():
    """Verify application boots up, serves health, and processes prediction without secrets."""
    with LocalSyncClient(app) as client:
        # 1. Health check
        res_health = client.get("/health")
        assert res_health.status_code == 200

        # 2. Model info
        res_info = client.get("/v1/model-info")
        assert res_info.status_code == 200

        # 3. Predict sample
        sample_request = {
            "lead_time_hours": 24.0,
            "slot_start_hour": 18,
            "slot_end_hour": 20,
            "slot_duration_hours": 2,
            "is_peak_slot": 1,
            "is_weekend_slot": 0,
            "customer_region": "East",
            "product_category": "Grocery",
            "shipping_mode": "Express",
            "base_shipping_cost": 248.0,
            "order_weekday": 3,
            "order_month": 6,
            "is_weekend_order": 0,
            "distance_km": 10.6,
            "weather_condition": "Clear",
            "package_weight_kg": 2.0,
            "carrier": "blue dart",
            "vehicle_type": "bike",
            "regional_slot_demand_7d": 1.0,
            "slot_capacity": 100,
            "slot_utilization_before_booking": 0.5,
            "base_slot_price": 256.48,
            "peak_surcharge": 25.0,
            "weather_surcharge": 0.0,
            "slot_price": 281.48,
            "price_per_km": 26.55,
            "price_vs_region_slot_median": 10.0,
        }

        res_pred = client.post("/v1/predict-slot", json=sample_request)
        assert res_pred.status_code == 200
        assert 0.0 <= res_pred.json()["p_booked"] <= 1.0

        # 4. Recommendation sample
        res_rec = client.post(
            "/v1/recommend-price",
            json={"slot": sample_request, "n_steps": 5},
        )
        assert res_rec.status_code == 200
        assert res_rec.json()["recommended_price"] > 0
