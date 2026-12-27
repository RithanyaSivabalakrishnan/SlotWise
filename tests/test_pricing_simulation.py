"""
Tests for order-level pricing and the simulation that chose the capacity weight.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import app
from ml.config import (
    BASE_PRICE_CEILING_MULTIPLIER,
    BASE_PRICE_FLOOR_MULTIPLIER,
    CAPACITY_WEIGHT,
    FINAL_DATASET_FILE,
    MAX_PRICE_CHANGE,
    MODEL_FEATURES,
    MODEL_PIPELINE_FILE,
    PRICING_SIMULATION_FILE,
)
from ml.features.choice_set import engineer_within_order_features
from ml.pricing.recommender import PricingPolicyConfig, SlotPriceRecommender, policy_score


@pytest.fixture(scope="module")
def orders():
    df = pd.read_parquet(FINAL_DATASET_FILE)
    df = df[df["split"] == "validation"].sort_values(["order_id", "slot_start_hour"])
    return df.iloc[:900].reset_index(drop=True)


@pytest.fixture(scope="module")
def recommender():
    return SlotPriceRecommender(joblib.load(MODEL_PIPELINE_FILE))


def test_policy_score_by_hand():
    """Revenue 0.5x100 + 0.5x200 = 150. Penalty 0.1 x 150 average x 0.5 fullness = 7.5."""
    score = policy_score(np.array([100.0, 200.0]), np.array([0.5, 0.5]), np.array([1.0, 0.0]), 0.1)
    assert score == pytest.approx(142.5)


def test_order_prices_keep_average_and_limits(recommender, orders):
    prices = recommender.recommend_order_prices(orders)[0]
    base = orders["base_shipping_cost"].to_numpy().reshape(-1, 3)
    current = orders["slot_price"].to_numpy().reshape(-1, 3)
    start = current.clip(base * BASE_PRICE_FLOOR_MULTIPLIER, base * BASE_PRICE_CEILING_MULTIPLIER)
    np.testing.assert_allclose(prices.mean(axis=1), start.mean(axis=1), atol=0.02)
    assert (np.abs(prices / start - 1) <= MAX_PRICE_CHANGE + 0.001).all()
    assert (prices >= base * BASE_PRICE_FLOOR_MULTIPLIER - 0.02).all()
    assert (prices <= base * BASE_PRICE_CEILING_MULTIPLIER + 0.02).all()


def test_fuller_slot_gets_a_higher_price(recommender, orders):
    """Nothing changes except how full the slot is."""
    slots = engineer_within_order_features(orders)[MODEL_FEATURES].iloc[:3].to_dict("records")
    config = PricingPolicyConfig(capacity_weight=0.5, n_steps=41)
    empty, full = (
        recommender.recommend_price(
            {**slots[0], "slot_utilization_before_booking": u}, config, slots[1:]
        ).recommended_price
        for u in (0.05, 0.95)
    )
    assert full > empty


def test_recommendations_are_not_stuck_at_the_lowest_price(recommender, orders):
    """The old hand-set weights sent about 80% of prices to the lower limit."""
    rows = engineer_within_order_features(orders)[MODEL_FEATURES].iloc[:150].to_dict("records")
    results = [
        recommender.recommend_price(rows[i], other_slots=rows[i + 1 : i + 3])
        for i in range(0, 150, 3)
    ]
    at_lowest = np.mean([r.recommended_price == r.evaluated_range["min_price"] for r in results])
    assert at_lowest < 0.5


def test_config_uses_the_simulated_weight():
    """The weight in config must be the one the simulation chose, not a hand-typed value."""
    report = json.loads(PRICING_SIMULATION_FILE.read_text(encoding="utf-8"))
    assert report["chosen_capacity_weight"] == CAPACITY_WEIGHT


def test_order_prices_endpoint(orders):
    slots = engineer_within_order_features(orders)[MODEL_FEATURES].iloc[:3].to_dict("records")
    body = TestClient(app).post("/v1/recommend-order-prices", json={"slots": slots}).json()
    assert len(body["slots"]) == 3
    assert body["average_price"] == pytest.approx(np.mean([s["slot_price"] for s in slots]), abs=0.02)
    assert sum(s["recommended_probability"] for s in body["slots"]) == pytest.approx(1, abs=1e-3)


def test_nearly_full_slots_are_never_discounted(recommender, orders):
    rows = orders.assign(slot_utilization_before_booking=np.tile([0.2, 0.4, 0.9], len(orders) // 3))
    base = rows["base_shipping_cost"].to_numpy().reshape(-1, 3)
    start = rows["slot_price"].to_numpy().reshape(-1, 3).clip(
        base * BASE_PRICE_FLOOR_MULTIPLIER, base * BASE_PRICE_CEILING_MULTIPLIER
    )
    prices = recommender.recommend_order_prices(rows)[0]
    assert (prices[:, 2] >= start[:, 2] - 0.02).all()

    slots = engineer_within_order_features(rows)[MODEL_FEATURES].iloc[:3].to_dict("records")
    single = recommender.recommend_price(slots[2], other_slots=slots[:2])
    assert single.recommended_price >= start[0, 2] - 0.02
