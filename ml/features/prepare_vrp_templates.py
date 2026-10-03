import numpy as np
import pandas as pd

from ml.config import (
    SLOT_START_HOUR,
    SLOT_DURATIONS,
    XY_FILE,
    TW_FILE,
    VRP_TEMPLATE_FILE,
    RANDOM_SEED,
)


def prepare_vrp_templates() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    xy = pd.read_excel(XY_FILE)
    tw = pd.read_excel(TW_FILE)

    xy.columns = xy.columns.str.strip().str.lower()
    tw.columns = tw.columns.str.strip().str.lower()

    coordinate_cols = [c for c in xy.columns if c in {"x", "y"}]
    if len(coordinate_cols) < 2:
        raise ValueError(
            "Expected planar coordinate columns named 'x' and 'y' in XY.xlsx"
        )

    coordinates = xy[coordinate_cols].dropna().copy()
    coordinates.columns = ["customer_x", "customer_y"]

    # Remove impossible or extreme coordinate values.
    coordinates = coordinates.replace([np.inf, -np.inf], np.nan).dropna()
    coordinates = coordinates[
        coordinates["customer_x"].between(coordinates["customer_x"].quantile(0.001),
                                          coordinates["customer_x"].quantile(0.999))
        & coordinates["customer_y"].between(coordinates["customer_y"].quantile(0.001),
                                            coordinates["customer_y"].quantile(0.999))
    ].reset_index(drop=True)

    slot_templates = pd.DataFrame(
        {
            "slot_start_hour": [SLOT_START_HOUR, 10, 12, 14, 16, 18, 20],
            "slot_duration_hours": [2, 2, 2, 2, 2, 2, 2],
        }
    )
    slot_templates["slot_end_hour"] = (
        slot_templates["slot_start_hour"] + slot_templates["slot_duration_hours"]
    )
    slot_templates["is_peak_slot"] = (
        (slot_templates["slot_start_hour"] >= 18)
        & (slot_templates["slot_start_hour"] < 22)
    ).astype(int)

    metadata = {
        "n_coordinate_templates": len(coordinates),
        "coordinate_x_range": [
            float(coordinates["customer_x"].min()),
            float(coordinates["customer_x"].max()),
        ],
        "coordinate_y_range": [
            float(coordinates["customer_y"].min()),
            float(coordinates["customer_y"].max()),
        ],
        "slot_templates": slot_templates.to_dict(orient="records"),
        "random_seed": RANDOM_SEED,
    }

    coordinates.to_parquet(
        VRP_TEMPLATE_FILE.with_suffix(".coordinates.parquet"),
        index=False,
    )
    slot_templates.to_parquet(
        VRP_TEMPLATE_FILE.with_suffix(".slots.parquet"),
        index=False,
    )

    import json
    with open(VRP_TEMPLATE_FILE.with_suffix(".metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved {len(coordinates):,} spatial templates and {len(slot_templates)} slot templates.")
    return coordinates


if __name__ == "__main__":
    prepare_vrp_templates()