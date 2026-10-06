import json

import numpy as np
import pandas as pd

from ml.config import (
    FINAL_DATASET_FILE,
    GENERATION_METADATA_FILE,
    MAX_LEAD_TIME_HOURS,
    MIN_LEAD_TIME_HOURS,
    N_CANDIDATE_SLOTS,
)

REQUIRED_COLUMNS = {
    "event_id",
    "order_id",
    "candidate_slot_id",
    "order_date",
    "split",
    "customer_region",
    "product_category",
    "shipping_mode",
    "base_shipping_cost",
    "slot_date",
    "slot_start_hour",
    "slot_end_hour",
    "slot_duration_hours",
    "is_peak_slot",
    "is_weekend_slot",
    "lead_time_hours",
    "distance_km",
    "weather_condition",
    "package_weight_kg",
    "slot_price",
    "price_per_km",
    "slot_selected",
    "estimated_failure_risk",
}

LEAKAGE_COLUMNS = {
    "delivery_date",
    "delivery_days",
    "delivery_status",
    "customer_rating",
    "actual_delivery_time_hours",
    "future_demand",
    "post_booking_utilization",
}


def validate_final_dataset() -> dict:
    df = pd.read_parquet(FINAL_DATASET_FILE)

    errors = []

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        errors.append(f"Missing required columns: {sorted(missing)}")

    leakage_present = LEAKAGE_COLUMNS & set(df.columns)
    if leakage_present:
        errors.append(f"Leakage columns present: {sorted(leakage_present)}")

    # One row per candidate slot.
    if df.duplicated(["event_id"]).any():
        errors.append("Duplicate event_id values found.")

    # Exactly N candidates per order.
    candidate_counts = df.groupby("order_id").size()
    if not (candidate_counts == N_CANDIDATE_SLOTS).all():
        errors.append(
            "Some orders do not have exactly "
            f"{N_CANDIDATE_SLOTS} candidate slots."
        )

    # Exactly one selected slot per order.
    selected_counts = df.groupby("order_id")["slot_selected"].sum()
    if not (selected_counts == 1).all():
        errors.append("Some orders do not have exactly one selected slot.")

    # Positive class rate.
    expected_positive_rate = 1 / N_CANDIDATE_SLOTS
    actual_positive_rate = df["slot_selected"].mean()
    if abs(actual_positive_rate - expected_positive_rate) > 0.01:
        errors.append(
            f"Unexpected positive rate: {actual_positive_rate:.4f}"
        )

    # Slot validity.
    if (df["slot_end_hour"] <= df["slot_start_hour"]).any():
        errors.append("Invalid slot window found.")

    if not df["slot_duration_hours"].isin([2, 4]).all():
        errors.append("Invalid slot duration found.")

    # Lead time validity.
    if (
        (df["lead_time_hours"] < MIN_LEAD_TIME_HOURS)
        | (df["lead_time_hours"] > MAX_LEAD_TIME_HOURS)
    ).any():
        errors.append("Lead time outside allowed range.")

    # Numeric validity.
    if (df["distance_km"] < 0).any():
        errors.append("Negative distance found.")

    if (df["package_weight_kg"] <= 0).any():
        errors.append("Non-positive package weight found.")

    if (df["slot_price"] <= 0).any():
        errors.append("Non-positive slot price found.")

    if df["carrier"].isna().any():
        errors.append("Missing carrier values found.")

    if df["vehicle_type"].isna().any():
        errors.append("Missing vehicle_type values found.")

    if (
        (df["slot_utilization_before_booking"] < 0)
        | (df["slot_utilization_before_booking"] > 1)
    ).any():
        errors.append("Utilization outside [0, 1].")

    # Split integrity.
    valid_splits = {"train", "validation", "test"}
    if not set(df["split"].unique()).issubset(valid_splits):
        errors.append("Invalid split labels found.")

    split_order = df.groupby("split")["order_date"].agg(["min", "max"])
    if (
        split_order.loc["train", "max"]
        >= split_order.loc["validation", "min"]
    ).any():
        errors.append("Train and validation date ranges overlap.")

    if (
        split_order.loc["validation", "max"]
        >= split_order.loc["test", "min"]
    ).any():
        errors.append("Validation and test date ranges overlap.")

    # Behavioral sanity checks.
    peak_price = df.loc[df["is_peak_slot"] == 1, "slot_price"].mean()
    off_peak_price = df.loc[df["is_peak_slot"] == 0, "slot_price"].mean()
    if peak_price <= off_peak_price:
        errors.append("Peak slots are not more expensive on average.")

    # Save validation report.
    report = {
        "status": "PASS" if not errors else "FAIL",
        "rows": int(len(df)),
        "orders": int(df["order_id"].nunique()),
        "positive_rate": float(actual_positive_rate),
        "peak_mean_price": float(peak_price),
        "off_peak_mean_price": float(off_peak_price),
        "split_summary": df["split"].value_counts().to_dict(),
        "errors": errors,
    }

    report_path = FINAL_DATASET_FILE.with_suffix(".validation.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    if errors:
        raise ValueError(f"Dataset validation failed:\n" + "\n".join(errors))

    print(f"Validation passed. Report saved to {report_path}")
    return report


if __name__ == "__main__":
    validate_final_dataset()