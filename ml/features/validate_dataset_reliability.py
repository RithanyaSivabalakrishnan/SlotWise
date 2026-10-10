"""
Validate the statistical and behavioral reliability of the final
delivery-slot choice dataset.

This script performs a deeper audit than validate_final_dataset.py:

- Target integrity
- Missing values
- Duplicate checks
- Time-based split integrity
- Business-rule checks
- Price-selection relationship
- Lead-time selection relationship
- Peak versus off-peak pricing
- Weather versus estimated failure risk
- Categorical distribution checks
- Basic descriptive statistics

It saves a JSON reliability report and prints a human-readable summary.

Run after:
    python -m ml.features.validate_final_dataset
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import (
    FINAL_DATASET_FILE,
    GENERATION_METADATA_FILE,
    DATA_PROCESSED,
)

REPORT_FILE = DATA_PROCESSED / "dataset_reliability_report.json"

MODEL_FEATURES = [
    "lead_time_hours",
    "slot_start_hour",
    "slot_end_hour",
    "slot_duration_hours",
    "is_peak_slot",
    "is_weekend_slot",
    "customer_region",
    "product_category",
    "shipping_mode",
    "base_shipping_cost",
    "order_weekday",
    "order_month",
    "is_weekend_order",
    "distance_km",
    "weather_condition",
    "package_weight_kg",
    "carrier",
    "vehicle_type",
    "regional_slot_demand_7d",
    "slot_capacity",
    "slot_utilization_before_booking",
    "base_slot_price",
    "peak_surcharge",
    "weather_surcharge",
    "slot_price",
    "price_per_km",
    "price_vs_region_slot_median",
]

TARGET = "slot_selected"

FORBIDDEN_MODEL_FEATURES = [
    "delivery_date",
    "delivery_days",
    "delivery_status",
    "customer_rating",
    "actual_delivery_time_hours",
    "selection_probability_latent",
    "selected_slot_rank",
    "simulated_delivery_status",
    "estimated_failure_risk",
]


def check_target_integrity(df: pd.DataFrame, report: dict) -> None:
    """
    Verify that each order has exactly one selected slot.
    """
    selected_per_order = (
        df.groupby("order_id")[TARGET]
        .sum()
    )

    report["target_integrity"] = {
        "rows": int(len(df)),
        "orders": int(df["order_id"].nunique()),
        "positive_rate": float(df[TARGET].mean()),
        "expected_positive_rate": 1 / 3,
        "selected_counts_per_order": (
            selected_per_order.value_counts().to_dict()
        ),
        "all_orders_have_one_selection": bool(
            (selected_per_order == 1).all()
        ),
    }

    if not report["target_integrity"]["all_orders_have_one_selection"]:
        report["errors"].append(
            "Some orders do not have exactly one selected slot."
        )


def check_missing_values(df: pd.DataFrame, report: dict) -> None:
    """
    Check missing values in model features and target.
    """
    feature_columns = [
        col for col in MODEL_FEATURES if col in df.columns
    ]

    columns_to_validate = feature_columns.copy()

    if TARGET in df.columns:
        columns_to_validate.append(TARGET)

    missing = (
        df[columns_to_validate]
        .isna()
        .sum()
    )

    missing = missing[missing > 0]

    report["missing_values"] = missing.to_dict()

    if not missing.empty:
        report["warnings"].append(
            f"Missing values found in columns: {missing.index.tolist()}"
        )


def check_duplicates(df: pd.DataFrame, report: dict) -> None:
    duplicate_event_ids = int(df["event_id"].duplicated().sum())

    report["duplicate_event_ids"] = duplicate_event_ids

    if duplicate_event_ids > 0:
        report["errors"].append(
            "Duplicate event_id values found."
        )


def check_time_split_integrity(df: pd.DataFrame, report: dict) -> None:
    """
    Verify that train, validation, and test splits are time-ordered
    and do not overlap.
    """
    split_summary = (
        df.groupby("split")
        .agg(
            rows=("event_id", "count"),
            orders=("order_id", "nunique"),
            min_order_date=("order_date", "min"),
            max_order_date=("order_date", "max"),
        )
        .sort_index()
    )

    report["split_summary"] = split_summary.to_dict(orient="index")

    train_max = split_summary.loc["train", "max_order_date"]
    validation_min = split_summary.loc["validation", "min_order_date"]
    validation_max = split_summary.loc["validation", "max_order_date"]
    test_min = split_summary.loc["test", "min_order_date"]

    if train_max >= validation_min:
        report["errors"].append(
            "Train and validation date ranges overlap."
        )

    if validation_max >= test_min:
        report["errors"].append(
            "Validation and test date ranges overlap."
        )


def check_business_rules(df: pd.DataFrame, report: dict) -> None:
    """
    Check that generated values obey basic logistics constraints.
    """
    invalid_slot_windows = int(
        (df["slot_end_hour"] <= df["slot_start_hour"]).sum()
    )

    invalid_lead_time = int(
        ((df["lead_time_hours"] <= 0) | (df["lead_time_hours"] > 168)).sum()
    )

    invalid_distance = int((df["distance_km"] < 0).sum())
    invalid_weight = int((df["package_weight_kg"] <= 0).sum())
    invalid_price = int((df["slot_price"] <= 0).sum())

    invalid_utilization = int(
        (
            (df["slot_utilization_before_booking"] < 0)
            | (df["slot_utilization_before_booking"] > 1)
        ).sum()
    )

    report["business_rule_checks"] = {
        "invalid_slot_windows": invalid_slot_windows,
        "invalid_lead_time": invalid_lead_time,
        "invalid_distance": invalid_distance,
        "invalid_weight": invalid_weight,
        "invalid_price": invalid_price,
        "invalid_utilization": invalid_utilization,
    }

    if invalid_slot_windows > 0:
        report["errors"].append("Invalid slot windows found.")

    if invalid_lead_time > 0:
        report["errors"].append("Invalid lead time found.")

    if invalid_distance > 0:
        report["errors"].append("Negative distance found.")

    if invalid_weight > 0:
        report["errors"].append("Non-positive package weight found.")

    if invalid_price > 0:
        report["errors"].append("Non-positive slot price found.")

    if invalid_utilization > 0:
        report["errors"].append("Utilization outside [0, 1].")


def check_behavioral_relationships(
    df: pd.DataFrame, report: dict
) -> None:
    """
    Check whether the synthetic data has realistic relationships.
    """
    # Peak versus off-peak pricing.
    peak_mean_price = df.loc[
        df["is_peak_slot"] == 1, "slot_price"
    ].mean()

    off_peak_mean_price = df.loc[
        df["is_peak_slot"] == 0, "slot_price"
    ].mean()

    report["pricing_behavior"] = {
        "mean_peak_price": float(peak_mean_price),
        "mean_off_peak_price": float(off_peak_mean_price),
        "peak_more_expensive": bool(peak_mean_price > off_peak_mean_price),
    }

    if peak_mean_price <= off_peak_mean_price:
        report["errors"].append(
            "Peak slots are not more expensive on average."
        )

    # Price versus selection probability.
    df["price_bin"] = pd.qcut(
        df["slot_price"],
        q=5,
        duplicates="drop",
    )

    price_effect = (
        df.groupby("price_bin", observed=True)[TARGET]
        .mean()
        .reset_index()
    )

    price_effect["price_bin"] = price_effect["price_bin"].astype(str)

    report["price_selection_relationship"] = (
        price_effect.to_dict(orient="records")
    )

    # Lead time versus selection probability.
    df["lead_time_bin"] = pd.qcut(
        df["lead_time_hours"],
        q=5,
        duplicates="drop",
    )

    lead_time_effect = (
        df.groupby("lead_time_bin", observed=True)[TARGET]
        .mean()
        .reset_index()
    )

    lead_time_effect["lead_time_bin"] = (
        lead_time_effect["lead_time_bin"].astype(str)
    )

    report["lead_time_selection_relationship"] = (
        lead_time_effect.to_dict(orient="records")
    )

    # Weather versus estimated failure risk.
    weather_risk = (
        df.groupby("weather_condition")["estimated_failure_risk"]
        .mean()
        .sort_values()
        .reset_index()
    )

    report["weather_failure_risk"] = (
        weather_failure_risk_to_dict(weather_risk)
    )


def weather_failure_risk_to_dict(
    weather_risk: pd.DataFrame
) -> dict:
    return {
        row["weather_condition"]: float(row["estimated_failure_risk"])
        for _, row in weather_risk.iterrows()
    }


def check_categorical_distributions(
    df: pd.DataFrame, report: dict
) -> None:
    """
    Check distributions of categorical fields.
    """
    categorical_columns = [
        "customer_region",
        "product_category",
        "shipping_mode",
        "weather_condition",
        "carrier",
        "vehicle_type",
    ]

    categorical_summary = {}

    for col in categorical_columns:
        if col in df.columns:
            categorical_summary[col] = (
                df[col].value_counts(dropna=False).to_dict()
            )

    report["categorical_distributions"] = categorical_summary


def check_numeric_distributions(
    df: pd.DataFrame, report: dict
) -> None:
    """
    Check distributions of key numeric fields.
    """
    numeric_columns = [
        "lead_time_hours",
        "distance_km",
        "package_weight_kg",
        "slot_price",
        "price_per_km",
        "slot_capacity",
        "slot_utilization_before_booking",
    ]

    numeric_summary = {}

    for col in numeric_columns:
        if col in df.columns:
            numeric_summary[col] = {
                "min": float(df[col].min()),
                "median": float(df[col].median()),
                "mean": float(df[col].mean()),
                "max": float(df[col].max()),
                "std": float(df[col].std()),
            }

    report["numeric_distributions"] = numeric_summary


def check_leakage(df: pd.DataFrame, report: dict) -> None:
    """
    Ensure forbidden columns are not used as model features.
    """
    leakage_found = [
        col
        for col in FORBIDDEN_MODEL_FEATURES
        if col in MODEL_FEATURES
    ]

    report["leakage_check"] = {
        "forbidden_columns_found_in_model_features": leakage_found,
        "is_clean": len(leakage_found) == 0,
    }

    if leakage_found:
        report["errors"].append(
            f"Leakage columns found in model features: {leakage_found}"
        )


def validate_dataset_reliability() -> dict:
    df = pd.read_parquet(FINAL_DATASET_FILE)

    report = {
        "status": "PASS",
        "errors": [],
        "warnings": [],
    }

    check_target_integrity(df, report)
    check_missing_values(df, report)
    check_duplicates(df, report)
    check_time_split_integrity(df, report)
    check_business_rules(df, report)
    check_behavioral_relationships(df, report)
    check_categorical_distributions(df, report)
    check_numeric_distributions(df, report)
    check_leakage(df, report)

    if report["errors"]:
        report["status"] = "FAIL"

    with open(REPORT_FILE, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"Reliability report saved to {REPORT_FILE}")
    print(f"Status: {report['status']}")

    if report["errors"]:
        print("Errors:")
        for error in report["errors"]:
            print(f"- {error}")

    if report["warnings"]:
        print("Warnings:")
        for warning in report["warnings"]:
            print(f"- {warning}")

    return report


if __name__ == "__main__":
    validate_dataset_reliability()