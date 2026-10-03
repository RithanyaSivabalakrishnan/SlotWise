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
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    required = {
        "delivery_partner",
        "package_type",
        "vehicle_type",
        "delivery_mode",
        "region",
        "weather_condition",
        "distance_km",
        "package_weight_kg",
        "delivery_time_hours",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing logistics columns: {missing}")

    # The source documentation warns that timestamps are placeholder 1970
    # values, so no temporal field is used here.
    df = df.dropna(subset=[
        "delivery_partner",
        "vehicle_type",
        "delivery_mode",
        "region",
        "weather_condition",
        "distance_km",
        "package_weight_kg",
        "delivery_time_hours",
    ])

    df["distance_km"] = pd.to_numeric(df["distance_km"], errors="coerce")
    df["package_weight_kg"] = pd.to_numeric(df["package_weight_kg"], errors="coerce")
    df["delivery_time_hours"] = pd.to_numeric(df["delivery_time_hours"], errors="coerce")

    df = df[
        (df["distance_km"] > 0)
        & (df["package_weight_kg"] > 0)
        & (df["delivery_time_hours"] > 0)
    ].copy()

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
            median_delivery_time_hours=("delivery_time_hours", "median"),
            records=("delivery_id", "count"),
        )
        .reset_index()
    )

    # Smooth sparse cells by adding a small pseudocount.
    reference["smoothed_weight"] = reference["records"] + 1

    reference.to_parquet(OPERATIONAL_REFERENCE_FILE, index=False)

    metadata = {
        "source_rows": int(len(df)),
        "reference_rows": int(len(reference)),
        "distance_bins": DISTANCE_LABELS,
        "timestamp_fields_used": False,
        "reason": (
            "Logistics timestamps are placeholder 1970 values and cannot be "
            "used for temporal alignment."
        ),
    }

    with open(OPERATIONAL_REFERENCE_FILE.with_suffix(".metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved {len(reference):,} operational reference profiles.")
    return reference


if __name__ == "__main__":
    build_operational_reference()