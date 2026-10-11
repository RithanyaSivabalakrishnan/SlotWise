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
    df = pd.read_parquet(FINAL_DATASET_FILE)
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
