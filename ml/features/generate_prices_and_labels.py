import json
from typing import Optional

import numpy as np
import pandas as pd

from ml.config import (
    BASE_PRICE_CEILING_MULTIPLIER,
    BASE_PRICE_FLOOR_MULTIPLIER,
    CANDIDATE_SLOTS_FILE,
    FAILURE_RISK_SENSITIVITY,
    FINAL_DATASET_FILE,
    GENERATION_METADATA_FILE,
    LEAD_TIME_SENSITIVITY,
    OFF_PEAK_DISCOUNT,
    PEAK_PREFERENCE,
    PEAK_SURCHARGE,
    PRICE_SENSITIVITY,
    PRICE_VARIATION,
    RANDOM_SEED,
    TEST_FRACTION,
    UTILITY_NOISE_SCALE,
    VALIDATION_FRACTION,
    WEATHER_SURCHARGE,
)


def list_price(df: pd.DataFrame) -> pd.Series:
    """The rule-based price: base price plus fixed peak and weather adjustments."""
    off_peak_discount = (1 - df["is_peak_slot"]) * OFF_PEAK_DISCOUNT
    return (
        df["base_slot_price"] + df["peak_surcharge"] + df["weather_surcharge"] - off_peak_discount
    )


def observable_utility(
    df: pd.DataFrame,
    reference: Optional[pd.DataFrame] = None,
    price_sensitivity: float = PRICE_SENSITIVITY,
) -> pd.Series:
    """
    The simulated customer's appeal score for each slot, before random taste.
    Price and lead time are standardised with the averages of reference, which must be
    the full dataset. It defaults to df itself.
    Evaluation also uses this to work out the best score any model could reach.
    """
    reference = df if reference is None else reference
    normalized_price = (
        (df["slot_price"] - reference["slot_price"].mean())
        / (reference["slot_price"].std() + 1e-9)
    )

    normalized_lead_time = (
        (df["lead_time_hours"] - reference["lead_time_hours"].mean())
        / (reference["lead_time_hours"].std() + 1e-9)
    )

    return (
        -price_sensitivity * normalized_price
        - LEAD_TIME_SENSITIVITY * normalized_lead_time
        + PEAK_PREFERENCE * df["is_peak_slot"]
        - FAILURE_RISK_SENSITIVITY * df["estimated_failure_risk"]
    )


def generate_prices_and_labels() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    df = pd.read_parquet(CANDIDATE_SLOTS_FILE)

    if df.empty:
        raise ValueError("No candidate slots found.")

    # 1. Price generation.
    distance_component = df["distance_km"] * 0.8
    service_component = df["shipping_mode"].map(
        {"Standard": 0.0, "Express": 18.0, "Same Day": 35.0}
    ).fillna(0.0)

    peak_surcharge = df["is_peak_slot"] * PEAK_SURCHARGE

    bad_weather = df["weather_condition"].isin(
        ["Rainy", "Stormy", "Foggy"]
    ).astype(int)
    weather_surcharge = bad_weather * WEATHER_SURCHARGE

    df["base_slot_price"] = (
        df["base_shipping_cost"]
        + distance_component
        + service_component
    ).round(2)

    df["peak_surcharge"] = peak_surcharge
    df["weather_surcharge"] = weather_surcharge

    # Independent price change per slot, so price also varies within peak
    # and within off-peak slots.
    price_multiplier = rng.uniform(
        1 - PRICE_VARIATION, 1 + PRICE_VARIATION, size=len(df)
    )

    df["slot_price"] = (
        list_price(df) * price_multiplier
    ).round(2)

    floor = df["base_shipping_cost"] * BASE_PRICE_FLOOR_MULTIPLIER
    ceiling = df["base_shipping_cost"] * BASE_PRICE_CEILING_MULTIPLIER
    df["slot_price"] = df["slot_price"].clip(lower=floor, upper=ceiling).round(2)

    df["price_per_km"] = (
        df["slot_price"] / df["distance_km"].clip(lower=0.1)
    ).round(3)

    # 2. Relative price feature.
    # This must be computed only within train after the split in a real
    # production pipeline. For dataset generation, we create a stable
    # global reference and explicitly document that the model pipeline
    # must recompute this feature using train-only statistics.
    region_slot_median = (
        df.groupby(["customer_region", "slot_start_hour"])["slot_price"]
        .transform("median")
    )
    df["price_vs_region_slot_median"] = (
        df["slot_price"] - region_slot_median
    ).round(2)

    # 3. Estimated delivery-risk score.
    # This is a post-selection business metric, not a choice-model feature.
    bad_weather = df["weather_condition"].isin(
        ["Rainy", "Stormy", "Foggy"]
    ).astype(int)

    distance_score = (df["distance_km"] - df["distance_km"].mean()) / (
        df["distance_km"].std() + 1e-9
    )

    df["estimated_failure_risk"] = (
        0.03
        + 0.02 * bad_weather
        + 0.015 * df["is_peak_slot"]
        + 0.01 * np.clip(distance_score, -2, 2)
    ).clip(0.005, 0.25).round(4)

    # 4. Choice utility and softmax probability.
    df["utility"] = observable_utility(df)

    df["utility_noise"] = rng.gumbel(
        loc=0,
        scale=UTILITY_NOISE_SCALE,
        size=len(df),
    )
    df["utility"] = df["utility"] + df["utility_noise"]

    df["selection_probability_latent"] = (
        df.groupby("order_id")["utility"]
        .transform(lambda x: np.exp(x - x.max()) / np.exp(x - x.max()).sum())
    )

    # 5. Select exactly one slot per order.
    df["slot_selected"] = 0

    def select_one_per_order(g):
        return g.sample(
            n=1,
            weights="selection_probability_latent",
            # Pass the shared generator, not a fixed seed. A fixed seed would
            # give every order the same random number and always favour the
            # middle slot. rng is seeded once, so results stay reproducible.
            random_state=rng,
        )

    selected = (
        df.groupby("order_id", group_keys=False)
        .apply(select_one_per_order, include_groups=False)
    )

    # selected has a MultiIndex (order_id, original_row_index).
    # We only need the row labels.
    if isinstance(selected.index, pd.MultiIndex):
        selected_indices = selected.index.get_level_values(-1).tolist()
    else:
        selected_indices = selected.index.tolist()

    df.loc[selected_indices, "slot_selected"] = 1
    
    # 6. Post-selection fields for business simulation.
    df["selected_slot_rank"] = (
        df.groupby("order_id")["slot_selected"].cumsum()
    )

    df["simulated_delivery_status"] = np.where(
        rng.random(size=len(df)) < df["estimated_failure_risk"],
        "Failed",
        "Delivered",
    )

    # 7. Save final dataset and metadata.
    final_columns = [
        "event_id",
        "order_id",
        "candidate_slot_id",
        "order_date",
        "split",
        "customer_region",
        "product_category",
        "shipping_mode",
        "base_shipping_cost",
        "order_weekday",
        "order_month",
        "is_weekend_order",
        "slot_date",
        "slot_start_hour",
        "slot_end_hour",
        "slot_duration_hours",
        "is_peak_slot",
        "is_weekend_slot",
        "lead_time_hours",
        "customer_x",
        "customer_y",
        "depot_x",
        "depot_y",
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
        "estimated_failure_risk",
        "slot_selected",
        "selection_probability_latent",
        "selected_slot_rank",
        "simulated_delivery_status",
    ]

    # Add split here based on order_date quantiles.
    df = df.sort_values("order_date").reset_index(drop=True)
    validation_cutoff = df["order_date"].quantile(
        1 - VALIDATION_FRACTION - TEST_FRACTION
    )
    test_cutoff = df["order_date"].quantile(1 - TEST_FRACTION)

    df["split"] = "train"
    df.loc[df["order_date"] >= validation_cutoff, "split"] = "validation"
    df.loc[df["order_date"] >= test_cutoff, "split"] = "test"

    df[final_columns].to_parquet(FINAL_DATASET_FILE, index=False)

    metadata = {
        "random_seed": RANDOM_SEED,
        "candidate_slots_per_order": 3,
        "rows": int(len(df)),
        "orders": int(df["order_id"].nunique()),
        "positive_rate": float(df["slot_selected"].mean()),
        "validation_cutoff": str(validation_cutoff),
        "test_cutoff": str(test_cutoff),
        "price_sensitivity": PRICE_SENSITIVITY,
        "price_variation": PRICE_VARIATION,
        "lead_time_sensitivity": LEAD_TIME_SENSITIVITY,
        "peak_preference": PEAK_PREFERENCE,
        "failure_risk_sensitivity": FAILURE_RISK_SENSITIVITY,
        "utility_noise_scale": UTILITY_NOISE_SCALE,
        "synthetic_fields": [
            "slot_selected",
            "selection_probability_latent",
            "estimated_failure_risk",
            "simulated_delivery_status",
            "slot_capacity",
            "slot_utilization_before_booking",
        ],
    }

    with open(GENERATION_METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved final dataset with {len(df):,} rows to {FINAL_DATASET_FILE}")
    return df


if __name__ == "__main__":
    generate_prices_and_labels()