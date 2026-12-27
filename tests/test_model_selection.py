"""
Tests for the conditional logit, the time-based folds and the model selection rule.
"""

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.config import FINAL_DATASET_FILE, MODEL_FEATURES, MODEL_PIPELINE_FILE
from ml.features.choice_set import choice_probabilities, engineer_within_order_features
from ml.training.conditional_logit import ConditionalLogit
from ml.training.train import chronological_folds, select_model


def test_conditional_logit_recovers_known_preferences():
    """On choices made with known coefficients, the model must find those coefficients."""
    rng = np.random.default_rng(0)
    true_coef = np.array([-1.0, 0.5])
    X = rng.normal(size=(20_000 * 3, 2))
    utility = (X @ true_coef + rng.gumbel(size=len(X))).reshape(-1, 3)
    y = (utility == utility.max(axis=1, keepdims=True)).astype(int).ravel()
    groups = np.repeat(np.arange(20_000), 3)

    shuffled = rng.permutation(len(X))
    model = ConditionalLogit().fit(X[shuffled], y[shuffled], groups[shuffled])
    np.testing.assert_allclose(model.coef_, true_coef, atol=0.05)


def test_conditional_logit_rejects_orders_without_one_choice():
    with pytest.raises(ValueError, match="exactly one chosen slot"):
        ConditionalLogit().fit(np.zeros((3, 1)), [1, 1, 0], [0, 0, 0])


def test_folds_never_train_on_the_future():
    df = pd.read_parquet(FINAL_DATASET_FILE)
    df = df[df["split"] == "train"]
    folds = list(chronological_folds(df))
    assert len(folds) == 5
    for fold_train, fold_val in folds:
        assert fold_train["order_date"].max() < fold_val["order_date"].min()
        assert not set(fold_train["order_id"]) & set(fold_val["order_id"])


def test_selection_prefers_simple_model_on_a_tie_and_better_model_otherwise():
    noise = np.random.default_rng(0).normal(0, 0.2, 5000)
    base = np.full(5000, 1.0)
    tied = {"conditional_logit": base + noise * 0.01, "logistic_regression": base, "xgboost_tuned": base - 1e-6}
    assert select_model(tied)[0] == "conditional_logit"
    clear_win = {**tied, "xgboost_tuned": base - 0.1 + noise}
    assert select_model(clear_win)[0] == "xgboost_tuned"


def test_saved_model_expects_fewer_bookings_at_higher_prices():
    """Raising one slot's price, with its rivals unchanged, must lower its probability."""
    df = pd.read_parquet(FINAL_DATASET_FILE)
    df = df[df["order_id"].isin(df["order_id"].unique()[-200:])].copy()
    pipeline = joblib.load(MODEL_PIPELINE_FILE)
    target = ~df.duplicated("order_id")
    before = choice_probabilities(pipeline, engineer_within_order_features(df), MODEL_FEATURES)
    df.loc[target, "slot_price"] *= 1.2
    after = choice_probabilities(pipeline, engineer_within_order_features(df), MODEL_FEATURES)
    assert (after[target] < before[target]).all()
