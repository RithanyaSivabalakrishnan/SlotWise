"""
Checks that serving and training agree, and that complete choice sets are used.
"""

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import app
from ml.config import FINAL_DATASET_FILE, MODEL_FEATURES, MODEL_PIPELINE_FILE
from ml.features.choice_set import build_choice_set_features, fit_region_slot_medians
from ml.pricing.recommender import SlotPriceRecommender
from ml.training.train import engineer_within_order_features, fit_transform_region_slot_median


@pytest.fixture(scope="module")
def raw_splits():
    df = pd.read_parquet(FINAL_DATASET_FILE)
    orders = df.loc[df["split"] == "test", "order_id"].unique()[:100]
    return df[df["split"] == "train"], df[df["order_id"].isin(orders)]


@pytest.fixture(scope="module")
def trained_view(raw_splits):
    """Test orders with features built the way training builds them."""
    _, test = fit_transform_region_slot_median(*raw_splits)
    return engineer_within_order_features(test)


@pytest.fixture(scope="module")
def recommender(raw_splits):
    return SlotPriceRecommender(
        joblib.load(MODEL_PIPELINE_FILE), fit_region_slot_medians(raw_splits[0])
    )


@pytest.fixture(scope="module")
def order_slots(trained_view):
    order_id = trained_view["order_id"].iloc[0]
    return trained_view.loc[trained_view["order_id"] == order_id, MODEL_FEATURES].to_dict("records")


def test_serving_features_match_training(raw_splits, trained_view):
    """The API path must rebuild exactly the features the model was trained on."""
    train, test = raw_splits
    price_dependent = [c for c in MODEL_FEATURES if c.startswith("price_") or c.endswith("_in_order")]
    stripped = test.drop(columns=[c for c in price_dependent if c in test.columns])
    served = build_choice_set_features(stripped, fit_region_slot_medians(train))
    pd.testing.assert_frame_equal(served[MODEL_FEATURES], trained_view[MODEL_FEATURES])


class RecordingPipeline:
    """Stands in for the model and remembers the features it was given."""

    def predict_proba(self, features):
        self.features = features
        return np.full((len(features), 2), 0.5)


def test_pricing_uses_same_rounding_as_training(order_slots):
    """At the current price, the model must see the exact features it was trained on."""
    pipeline = RecordingPipeline()
    slot = {**order_slots[0], "price_vs_order_mean": -11.6667}
    SlotPriceRecommender(pipeline).recommend_price(slot)
    current = pipeline.features[pipeline.features["slot_price"] == slot["slot_price"]].iloc[0]
    assert current["price_vs_order_mean"] == pytest.approx(-11.6667, abs=1e-9)


@pytest.mark.parametrize("current_price", [10.0, 400.0])
def test_price_limits_hold_when_current_price_is_outside(recommender, order_slots, current_price):
    """Base cost 100 allows 50 to 250, whatever the current price is."""
    slot = {**order_slots[0], "base_shipping_cost": 100.0, "slot_price": current_price}
    slot["slot_utilization_before_booking"] = 0.9
    result = recommender.recommend_price(slot)
    assert 50.0 <= result.recommended_price <= 250.0
    assert all(50.0 <= point.price <= 250.0 for point in result.candidate_curve)
    assert "outside the allowed limits" in result.policy_explanation


def test_full_choice_set_recommendation(recommender, order_slots):
    """With rivals supplied, the current probability is this slot's share of the choice set."""
    shares = recommender.predict_choice_set(order_slots)
    assert sum(shares) == pytest.approx(1.0)
    result = recommender.recommend_price(order_slots[1], other_slots=[order_slots[0], order_slots[2]])
    assert result.used_full_choice_set
    assert result.current_probability == pytest.approx(shares[1], abs=1e-3)


def test_predict_choice_endpoint(order_slots):
    client = TestClient(app)
    body = client.post("/v1/predict-choice", json={"slots": order_slots}).json()
    assert sum(body["probabilities"]) == pytest.approx(1.0, abs=1e-3)
    assert body["most_likely_index"] == int(np.argmax(body["probabilities"]))


def test_choice_set_validation(order_slots):
    """Exactly three slots are needed, and all must belong to the same order."""
    client = TestClient(app)
    assert client.post("/v1/predict-choice", json={"slots": order_slots[:2]}).status_code == 422
    moved = [{**order_slots[0], "distance_km": 999.0}, *order_slots[1:]]
    assert client.post("/v1/predict-choice", json={"slots": moved}).status_code == 422


def test_recommend_price_accepts_other_slots(order_slots):
    """Old single-slot requests keep working; adding the rivals switches to exact mode."""
    client = TestClient(app)
    single = client.post("/v1/recommend-price", json={"slot": order_slots[0]}).json()
    full = client.post(
        "/v1/recommend-price", json={"slot": order_slots[0], "other_slots": order_slots[1:]}
    ).json()
    assert single["used_full_choice_set"] is False
    assert full["used_full_choice_set"] is True
