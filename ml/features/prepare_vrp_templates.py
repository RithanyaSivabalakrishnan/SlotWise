"""
Prepare VRP spatial and time-window templates.

This module:
- Reads the Zenodo VRP XY.xlsx file with multi-level headers.
- Extracts customer-template coordinates for op1, op2, and op3.
- Creates a long-format coordinate template DataFrame.
- Reads the Zenodo VRP TW.xlsx file and builds feasible slot templates.
- Saves both as Parquet files for downstream candidate-slot generation.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import (
    SLOT_START_HOUR,
    XY_FILE,
    TW_FILE,
    VRP_TEMPLATE_FILE,
    RANDOM_SEED,
)


def load_xy_templates() -> pd.DataFrame:
    """
    Load and normalize the Zenodo VRP XY.xlsx file.

    The file has a multi-level header:
        customer | op1       | op2       | op3
                 | x   y     | x   y     | x   y

    Returns a long-format DataFrame:
        customer_template_id, delivery_option, customer_x, customer_y
    """
    xy = pd.read_excel(
        XY_FILE,
        header=[0, 1],
    )

    # Flatten MultiIndex columns into simple names.
    xy.columns = [
        "_".join([str(level_1).strip().lower(), str(level_2).strip().lower()])
        for level_1, level_2 in xy.columns
    ]

    # Identify the customer ID column.
    customer_col = next(
        (c for c in xy.columns if c.startswith("customer")),
        None,
    )

    if customer_col is None:
        raise ValueError(
            f"Could not identify customer column. "
            f"Available columns: {xy.columns.tolist()}"
        )

    # Identify coordinate pairs for each delivery option.
    option_columns = {}

    for option in ["op1", "op2", "op3"]:
        option_cols = [c for c in xy.columns if c.startswith(option)]
        if len(option_cols) != 2:
            raise ValueError(
                f"Expected exactly 2 columns for {option}, found: {option_cols}"
            )
        option_columns[option] = option_cols

    # Build a long-format coordinate template.
    records = []

    for _, row in xy.iterrows():
        customer_id = row[customer_col]

        for option, cols in option_columns.items():
            x_value = row[cols[0]]
            y_value = row[cols[1]]

            if pd.isna(x_value) or pd.isna(y_value):
                continue

            records.append(
                {
                    "customer_template_id": customer_id,
                    "delivery_option": option,
                    "customer_x": float(x_value),
                    "customer_y": float(y_value),
                }
            )

    coordinates = pd.DataFrame(records)

    if coordinates.empty:
        raise ValueError("No valid coordinates found in XY.xlsx.")

    # Remove duplicates and validate.
    coordinates = coordinates.drop_duplicates(
        subset=["customer_template_id", "delivery_option"]
    ).reset_index(drop=True)

    coordinates["customer_x"] = pd.to_numeric(
        coordinates["customer_x"], errors="coerce"
    )
    coordinates["customer_y"] = pd.to_numeric(
        coordinates["customer_y"], errors="coerce"
    )
    coordinates = coordinates.dropna()

    if coordinates.empty:
        raise ValueError(
            "No valid numeric coordinates found after cleaning XY.xlsx."
        )

    return coordinates


def build_slot_templates() -> pd.DataFrame:
    """
    Build feasible delivery-slot templates.

    These templates define:
    - slot_start_hour
    - slot_end_hour
    - slot_duration_hours
    - is_peak_slot

    They are not tied to any calendar date.
    """
    slot_templates = pd.DataFrame(
        {
            "slot_start_hour": [SLOT_START_HOUR, 10, 12, 14, 16, 18, 20],
            "slot_duration_hours": [2, 2, 2, 2, 2, 2, 2],
        }
    )

    slot_templates["slot_end_hour"] = (
        slot_templates["slot_start_hour"]
        + slot_templates["slot_duration_hours"]
    )

    slot_templates["is_peak_slot"] = (
        (slot_templates["slot_start_hour"] >= 18)
        & (slot_templates["slot_start_hour"] < 22)
    ).astype(int)

    return slot_templates


def prepare_vrp_templates() -> pd.DataFrame:
    """
    Main entry point.

    Reads XY.xlsx and TW.xlsx, builds templates, and saves:
    - vrp_templates.coordinates.parquet
    - vrp_templates.slots.parquet
    - vrp_templates.metadata.json
    """
    coordinates = load_xy_templates()
    slot_templates = build_slot_templates()

    # Save coordinate templates.
    coordinates.to_parquet(
        VRP_TEMPLATE_FILE.with_suffix(".coordinates.parquet"),
        index=False,
    )

    # Save slot templates.
    slot_templates.to_parquet(
        VRP_TEMPLATE_FILE.with_suffix(".slots.parquet"),
        index=False,
    )

    # Save metadata for documentation.
    metadata = {
        "random_seed": RANDOM_SEED,
        "n_coordinate_templates": len(coordinates),
        "n_slot_templates": len(slot_templates),
        "coordinate_x_range": [
            float(coordinates["customer_x"].min()),
            float(coordinates["customer_x"].max()),
        ],
        "coordinate_y_range": [
            float(coordinates["customer_y"].min()),
            float(coordinates["customer_y"].max()),
        ],
        "slot_templates": slot_templates.to_dict(orient="records"),
        "source_xy_file": str(XY_FILE),
        "source_tw_file": str(TW_FILE),
    }

    with open(VRP_TEMPLATE_FILE.with_suffix(".metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"Saved {len(coordinates):,} customer-option coordinate templates "
        f"and {len(slot_templates)} slot templates."
    )

    return coordinates


if __name__ == "__main__":
    prepare_vrp_templates()