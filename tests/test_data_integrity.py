"""
Unit tests for dataset schema integrity, split separation, and leakage prevention.
"""

import pandas as pd
import pytest

from ml.config import (
    FINAL_DATASET_FILE,
    FORBIDDEN_MODEL_FEATURES,
    MODEL_FEATURES,
    N_CANDIDATE_SLOTS,
    RAW_MODEL_FEATURES,
    TARGET,
    WITHIN_ORDER_FEATURES,
)


@pytest.fixture(scope="module")
def dataset():
    """Load the final processed dataset once for data integrity checks."""
    assert FINAL_DATASET_FILE.exists(), f"Final dataset missing at {FINAL_DATASET_FILE}"
    df = pd.read_parquet(FINAL_DATASET_FILE)
    return df


def test_required_columns_and_types(dataset):
    """Verify all RAW_MODEL_FEATURES and TARGET are present with no nulls in the raw parquet.
    Within-order contrast features (WITHIN_ORDER_FEATURES) are engineered at runtime
    and are not stored in the raw parquet file."""
    assert TARGET in dataset.columns, f"Target '{TARGET}' not found."
    for col in RAW_MODEL_FEATURES:
        assert col in dataset.columns, f"Required feature '{col}' missing from dataset."
        assert dataset[col].isna().sum() == 0, f"Feature '{col}' contains NaN values."
    # Verify within-order features are NOT in raw parquet (they're computed at runtime)
    for col in WITHIN_ORDER_FEATURES:
        assert col not in dataset.columns, (
            f"Within-order engineered feature '{col}' should NOT be stored in raw parquet "
            "(it is computed at training/evaluation time to prevent data leakage)."
        )


def test_one_selected_slot_per_order(dataset):
    """Verify that every order has exactly N candidate slots and exactly 1 selected slot."""
    order_counts = dataset.groupby("order_id").size()
    assert (order_counts == N_CANDIDATE_SLOTS).all(), (
        f"Some orders do not have exactly {N_CANDIDATE_SLOTS} candidate slots."
    )

    selected_per_order = dataset.groupby("order_id")[TARGET].sum()
    assert (selected_per_order == 1).all(), (
        "Some orders do not have exactly one selected slot."
    )


def test_target_binary_values(dataset):
    """Verify target contains only binary values (0 or 1)."""
    unique_targets = set(dataset[TARGET].unique())
    assert unique_targets.issubset({0, 1}), f"Non-binary target values found: {unique_targets}"


def test_no_order_leakage_across_splits(dataset):
    """Verify zero order overlap between train, validation, and test splits."""
    splits = set(dataset["split"].unique())
    assert {"train", "validation", "test"}.issubset(splits)

    train_orders = set(dataset.loc[dataset["split"] == "train", "order_id"])
    val_orders = set(dataset.loc[dataset["split"] == "validation", "order_id"])
    test_orders = set(dataset.loc[dataset["split"] == "test", "order_id"])

    assert len(train_orders & val_orders) == 0, "Train and Validation order overlap!"
    assert len(val_orders & test_orders) == 0, "Validation and Test order overlap!"
    assert len(train_orders & test_orders) == 0, "Train and Test order overlap!"


def test_chronological_split_ordering(dataset):
    """Verify order dates strictly respect time order without overlap."""
    summary = dataset.groupby("split")["order_date"].agg(["min", "max"])

    train_max = summary.loc["train", "max"]
    val_min = summary.loc["validation", "min"]
    val_max = summary.loc["validation", "max"]
    test_min = summary.loc["test", "min"]

    assert train_max < val_min, f"Train max ({train_max}) >= Validation min ({val_min})"
    assert val_max < test_min, f"Validation max ({val_max}) >= Test min ({test_min})"


def test_forbidden_feature_leakage_exclusion():
    """Verify that forbidden post-choice columns are not in MODEL_FEATURES."""
    forbidden_leak = set(MODEL_FEATURES) & set(FORBIDDEN_MODEL_FEATURES)
    assert len(forbidden_leak) == 0, (
        f"Target leakage detected! Forbidden columns found in MODEL_FEATURES: {forbidden_leak}"
    )


def test_region_slot_median_train_only_isolation(dataset):
    """Verify fit_transform_region_slot_median uses strictly training-split statistics."""
    from ml.training.train import fit_transform_region_slot_median

    train_sub = dataset[dataset["split"] == "train"].iloc[:300].copy()
    test_sub_a = dataset[dataset["split"] == "test"].iloc[:150].copy()
    test_sub_b = test_sub_a.copy()
    test_sub_b["slot_price"] = test_sub_b["slot_price"] * 10.0

    tr_a, _ = fit_transform_region_slot_median(train_sub, test_sub_a)
    tr_b, _ = fit_transform_region_slot_median(train_sub, test_sub_b)
    pd.testing.assert_series_equal(
        tr_a["price_vs_region_slot_median"],
        tr_b["price_vs_region_slot_median"],
    )


def test_choices_follow_simulated_probabilities(dataset):
    """
    Slots must be chosen about as often as the simulator intended.
    Guards against re-seeding the sampler per order, which made the middle
    slot win ~75% of the time regardless of its probability.
    """
    df = dataset.sort_values(["order_id", "slot_start_hour"])
    position = df.groupby("order_id").cumcount()
    rates = df.groupby(position)[["slot_selected", "selection_probability_latent"]].mean()
    gap = (rates["slot_selected"] - rates["selection_probability_latent"]).abs()
    assert (gap < 0.02).all(), f"Choice rates do not match intended probabilities:\n{rates}"


def test_price_is_not_a_copy_of_peak_hours(dataset):
    """The dearest slot in an order must not always be a peak slot."""
    dearest = dataset.loc[dataset.groupby("order_id")["slot_price"].idxmax()]
    assert dearest["is_peak_slot"].mean() < 0.90


def test_customers_prefer_cheaper_slots(dataset):
    """
    With peak status held equal, slots priced below their order average must
    be chosen more often than slots priced above it.
    """
    order_mean = dataset.groupby("order_id")["slot_price"].transform("mean")
    is_cheaper = dataset["slot_price"] < order_mean
    rates = dataset.groupby(["is_peak_slot", is_cheaper])["slot_selected"].mean()
    for peak in (0, 1):
        assert rates[(peak, True)] > rates[(peak, False)] + 0.03, rates
