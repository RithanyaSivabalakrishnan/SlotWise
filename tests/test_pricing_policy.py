"""
Unit tests for the transparent dynamic slot price recommendation policy.
"""

import joblib
import pandas as pd
import pytest

from ml.config import FINAL_DATASET_FILE, MODEL_FEATURES, MODEL_PIPELINE_FILE
from ml.pricing.recommender import PricingPolicyConfig, SlotPriceRecommender


@pytest.fixture(scope="module")
def recommender():
    assert MODEL_PIPELINE_FILE.exists()
    pipeline = joblib.load(MODEL_PIPELINE_FILE)
    return SlotPriceRecommender(pipeline)


@pytest.fixture(scope="module")
def sample_slot():
    from ml.training.train import engineer_within_order_features
    df = pd.read_parquet(FINAL_DATASET_FILE)
    df = engineer_within_order_features(df[df["split"] == "train"].copy())
    return df[MODEL_FEATURES].iloc[0].to_dict()


def test_recommendation_bounds(recommender, sample_slot):
    """Verify recommended price falls strictly within the configured multiplier bounds."""
    config = PricingPolicyConfig(min_price_multiplier=0.6, max_price_multiplier=2.2, n_steps=12)
    result = recommender.recommend_price(sample_slot, config)

    min_bound = result.evaluated_range["min_price"]
    max_bound = result.evaluated_range["max_price"]

    assert min_bound <= result.recommended_price <= max_bound
    assert 0.0 <= result.recommended_probability <= 1.0
    assert 0.0 <= result.current_probability <= 1.0
    assert len(result.candidate_curve) >= 12
    assert "Evaluated" in result.policy_explanation


def test_recommendation_rejects_negative_costs(recommender, sample_slot):
    """Verify that negative base shipping cost raises ValueError."""
    bad_slot = dict(sample_slot)
    bad_slot["base_shipping_cost"] = -50.0

    with pytest.raises(ValueError, match="base_shipping_cost must be positive"):
        recommender.recommend_price(bad_slot)


def test_recommendation_rejects_invalid_utilization(recommender, sample_slot):
    """Verify that utilization outside [0, 1] raises ValueError."""
    bad_slot = dict(sample_slot)
    bad_slot["slot_utilization_before_booking"] = 1.5

    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        recommender.recommend_price(bad_slot)


def test_policy_config_validation():
    """Verify PricingPolicyConfig rejects max_multiplier <= min_multiplier."""
    with pytest.raises(ValueError):
        PricingPolicyConfig(min_price_multiplier=2.0, max_price_multiplier=1.0)


def test_recommendation_varies_by_operational_context(recommender, sample_slot):
    """
    Verify that dynamic pricing adjusts based on operational context:
    Peak + Stormy + High Utilization should produce a different (higher) recommendation
    than Off-Peak + Clear + Slack Utilization.
    """
    congested_slot = dict(sample_slot)
    congested_slot["is_peak_slot"] = 1
    congested_slot["weather_condition"] = "Stormy"
    congested_slot["slot_utilization_before_booking"] = 0.85
    congested_slot["lead_time_hours"] = 6

    slack_slot = dict(sample_slot)
    slack_slot["is_peak_slot"] = 0
    slack_slot["weather_condition"] = "Clear"
    slack_slot["slot_utilization_before_booking"] = 0.20
    slack_slot["lead_time_hours"] = 48

    res_congested = recommender.recommend_price(congested_slot)
    res_slack = recommender.recommend_price(slack_slot)

    # Prices must not be identical
    assert res_congested.recommended_price != res_slack.recommended_price
    # Congested slot should recommend higher price than slack slot
    assert res_congested.recommended_price > res_slack.recommended_price
    assert "congested" in res_congested.policy_explanation.lower() or "peak" in res_congested.policy_explanation.lower()


def test_recommendation_edge_utilization_values(recommender, sample_slot):
    """Verify recommender cleanly handles boundary utilization values 0.0 and 1.0."""
    zero_slot = dict(sample_slot)
    zero_slot["slot_utilization_before_booking"] = 0.0
    res_zero = recommender.recommend_price(zero_slot)
    assert res_zero.recommended_price > 0

    full_slot = dict(sample_slot)
    full_slot["slot_utilization_before_booking"] = 1.0
    res_full = recommender.recommend_price(full_slot)
    assert res_full.recommended_price > 0


def test_recommendation_anchors_on_slot_price(recommender, sample_slot):
    """Verify candidate search anchors around slot_price rather than purely base_shipping_cost."""
    slot_a = dict(sample_slot)
    slot_a["slot_price"] = 150.0

    slot_b = dict(sample_slot)
    slot_b["slot_price"] = 350.0

    res_a = recommender.recommend_price(slot_a)
    res_b = recommender.recommend_price(slot_b)

    # Lower starting slot price should evaluate a lower search range
    assert res_a.evaluated_range["min_price"] < res_b.evaluated_range["min_price"]
    assert res_a.evaluated_range["max_price"] < res_b.evaluated_range["max_price"]

