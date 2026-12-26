"""
Unit tests for model pipeline artifact loading, prediction outputs, and probability bounds.
"""

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.config import (
    FINAL_DATASET_FILE,
    MODEL_FEATURES,
    MODEL_METADATA_FILE,
    MODEL_PIPELINE_FILE,
)


@pytest.fixture(scope="module")
def pipeline():
    """Load the trained frozen pipeline artifact."""
    assert MODEL_PIPELINE_FILE.exists(), f"Model pipeline missing at {MODEL_PIPELINE_FILE}"
    return joblib.load(MODEL_PIPELINE_FILE)


@pytest.fixture(scope="module")
def sample_test_data():
    """Retrieve sample rows from the held-out test split with within-order features engineered."""
    from ml.training.train import engineer_within_order_features
    df = pd.read_parquet(FINAL_DATASET_FILE)
    test_df = df[df["split"] == "test"]
    test_df = engineer_within_order_features(test_df.copy())
    return test_df[MODEL_FEATURES].iloc[:10]


def test_pipeline_loading(pipeline):
    """Verify that the model pipeline is loaded and has a predict_proba method."""
    assert hasattr(pipeline, "predict_proba"), "Pipeline must expose predict_proba method."


def test_prediction_probability_bounds(pipeline, sample_test_data):
    """Verify all predicted probabilities lie strictly between 0.0 and 1.0."""
    probas = pipeline.predict_proba(sample_test_data)[:, 1]
    assert len(probas) == len(sample_test_data)
    assert np.all(probas >= 0.0), f"Negative probability predicted: {probas}"
    assert np.all(probas <= 1.0), f"Probability exceeding 1.0 predicted: {probas}"


def test_prediction_reproducibility(pipeline, sample_test_data):
    """Verify inference is deterministic given the same input."""
    p1 = pipeline.predict_proba(sample_test_data)[:, 1]
    p2 = pipeline.predict_proba(sample_test_data)[:, 1]
    np.testing.assert_allclose(p1, p2, atol=1e-7)


def test_model_metadata_exists():
    """Verify model metadata artifact exists and records essential fields."""
    assert MODEL_METADATA_FILE.exists()
    import json
    with open(MODEL_METADATA_FILE, "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert "model_version" in meta
    assert "features" in meta
    assert len(meta["features"]) == len(MODEL_FEATURES)
    assert "limitations_caveat" in meta
    assert "validation_comparison" in meta
    assert "cross_validation" in meta
    assert meta["cross_validation"]["n_splits"] == 5
    models = {"conditional_logit", "logistic_regression", "xgboost_tuned"}
    assert set(meta["cross_validation"]["aggregate_metrics"]) == models
    assert meta["selected_model"] == meta["model_selection"]["selected_model"]


def test_choice_set_probability_normalization(pipeline):
    """Verify that normalizing predicted candidate probabilities across an order sums to 1.0."""
    from ml.training.train import engineer_within_order_features
    df = pd.read_parquet(FINAL_DATASET_FILE)
    test_df = df[df["split"] == "test"]
    test_df = engineer_within_order_features(test_df.copy())
    sample_orders = test_df["order_id"].unique()[:10]
    sample_df = test_df[test_df["order_id"].isin(sample_orders)].copy()

    sample_df["score"] = pipeline.predict_proba(sample_df[MODEL_FEATURES])[:, 1]
    order_sums = sample_df.groupby("order_id")["score"].transform("sum")
    sample_df["norm_prob"] = sample_df["score"] / order_sums

    sums_per_order = sample_df.groupby("order_id")["norm_prob"].sum()
    np.testing.assert_allclose(sums_per_order.values, 1.0, atol=1e-6)
    assert (sample_df["norm_prob"] >= 0.0).all()
    assert (sample_df["norm_prob"] <= 1.0).all()


def test_choice_set_ranking_structure(pipeline):
    """Verify within-order ranking produces ranks 1, 2, 3 for complete orders with 3 candidates."""
    from ml.training.train import engineer_within_order_features
    df = pd.read_parquet(FINAL_DATASET_FILE)
    test_df = df[df["split"] == "test"]
    test_df = engineer_within_order_features(test_df.copy())
    sample_orders = test_df["order_id"].unique()[:5]
    sample_df = test_df[test_df["order_id"].isin(sample_orders)].copy()

    sample_df["score"] = pipeline.predict_proba(sample_df[MODEL_FEATURES])[:, 1]
    sample_df["rank"] = sample_df.groupby("order_id")["score"].rank(ascending=False, method="first")

    for _, order_group in sample_df.groupby("order_id"):
        assert len(order_group) == 3
        assert sorted(order_group["rank"].tolist()) == [1.0, 2.0, 3.0]

