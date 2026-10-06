"""
Build operational reference distributions from the delivery-logistics dataset.

This version:
- Ignores delivery_time_hours and expected_time_hours because they are
  corrupted 1970 timestamps with nanosecond offsets.
- Uses only reliable fields: delivery_mode, region, weather_condition,
  distance_km, package_weight_kg, vehicle_type, delivery_partner.
- Produces a non-empty reference table for downstream sampling.
"""

import json

import numpy as np
import pandas as pd

from ml.config import (
    LOGISTICS_FILE,
    OPERATIONAL_REFERENCE_FILE,
    RANDOM_SEED,
)

DISTANCE_BINS = [0, 25, 75, 150, 250, np.inf]
DISTANCE_LABELS = ["0-25km", "25-75km", "75-150km", "150-250km", "250km+"]


def build_operational_reference() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    df = pd.read_csv(LOGISTICS_FILE)

    # Normalize headers.
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )

    # Identify usable columns.
    required = [
        "delivery_partner",
        "vehicle_type",
        "delivery_mode",
        "region",
        "weather_condition",
        "distance_km",
        "package_weight_kg",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. "
            f"Available columns: {df.columns.tolist()}"
        )

    # Drop rows with missing critical fields.
    before_drop = len(df)
    df = df.dropna(subset=required)
    after_drop = len(df)

    # Convert numerics.
    for col in ["distance_km", "package_weight_kg"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Filter to positive, finite values.
    df = df[
        (df["distance_km"] > 0)
        & (df["distance_km"].notna())
        & (df["package_weight_kg"] > 0)
        & (df["package_weight_kg"].notna())
    ].copy()

    after_filter = len(df)

    if after_filter == 0:
        print("No rows remain after filtering. Saving empty reference.")
        reference = pd.DataFrame()
        reference.to_parquet(OPERATIONAL_REFERENCE_FILE, index=False)

        metadata = {
            "source_rows_original": int(before_drop),
            "source_rows_after_cleaning": 0,
            "reference_rows": 0,
            "distance_bins": DISTANCE_LABELS,
            "timestamp_fields_used": False,
            "reason": (
                "All rows were filtered out due to missing or invalid values. "
                "Time fields are corrupted 1970 timestamps and are ignored."
            ),
        }

        with open(OPERATIONAL_REFERENCE_FILE.with_suffix(".metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

        return reference

    # Create distance bins.
    df["distance_bin"] = pd.cut(
        df["distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        right=False,
    )

    reference = (
        df.groupby(
            ["delivery_mode", "region", "weather_condition", "distance_bin"],
            observed=True,
        )
        .agg(
            median_distance_km=("distance_km", "median"),
            median_package_weight_kg=("package_weight_kg", "median"),
            records=("delivery_id", "count"),
        )
        .reset_index()
    )

    # Also create a simpler reference for vehicle and carrier sampling.
    vehicle_dist = (
        df.groupby(["delivery_mode", "region", "vehicle_type"])
        .agg(vehicle_records=("delivery_id", "count"))
        .reset_index()
    )
    vehicle_dist["vehicle_smoothed_weight"] = vehicle_dist["vehicle_records"] + 1

    carrier_dist = (
        df.groupby(["delivery_mode", "region", "delivery_partner"])
        .agg(carrier_records=("delivery_id", "count"))
        .reset_index()
    )
    carrier_dist["carrier_smoothed_weight"] = carrier_dist["carrier_records"] + 1

    # Save main reference.
    reference.to_parquet(OPERATIONAL_REFERENCE_FILE, index=False)

    # Save auxiliary distributions.
    vehicle_dist.to_parquet(
        OPERATIONAL_REFERENCE_FILE.with_suffix(".vehicle_dist.parquet"),
        index=False,
    )
    carrier_dist.to_parquet(
        OPERATIONAL_REFERENCE_FILE.with_suffix(".carrier_dist.parquet"),
        index=False,
    )

    metadata = {
        "source_rows_original": int(before_drop),
        "source_rows_after_cleaning": int(after_filter),
        "reference_rows": int(len(reference)),
        "distance_bins": DISTANCE_LABELS,
        "timestamp_fields_used": False,
        "reason": (
            "delivery_time_hours and expected_time_hours are corrupted "
            "1970 timestamps with nanosecond offsets and are ignored. "
            "Only spatial and operational distributions are used."
        ),
        "auxiliary_files": [
            str(OPERATIONAL_REFERENCE_FILE.with_suffix(".vehicle_dist.parquet")),
            str(OPERATIONAL_REFERENCE_FILE.with_suffix(".carrier_dist.parquet")),
        ],
    }

    with open(OPERATIONAL_REFERENCE_FILE.with_suffix(".metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved {len(reference):,} operational reference profiles.")
    print(f"Saved {len(vehicle_dist):,} vehicle distribution rows.")
    print(f"Saved {len(carrier_dist):,} carrier distribution rows.")
    return reference


if __name__ == "__main__":
    build_operational_reference()