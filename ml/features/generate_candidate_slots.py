import json

import numpy as np
import pandas as pd

from ml.config import (
    BASE_ORDERS_FILE,
    CANDIDATE_SLOTS_FILE,
    MAX_LEAD_TIME_HOURS,
    MIN_LEAD_TIME_HOURS,
    N_CANDIDATE_SLOTS,
    OPERATIONAL_REFERENCE_FILE,
    RANDOM_SEED,
    SLOT_START_HOUR,
    VRP_TEMPLATE_FILE,
)


def generate_candidate_slots() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    orders = pd.read_parquet(BASE_ORDERS_FILE)
    coordinates = pd.read_parquet(
        VRP_TEMPLATE_FILE.with_suffix(".coordinates.parquet")
    )
    slot_templates = pd.read_parquet(
        VRP_TEMPLATE_FILE.with_suffix(".slots.parquet")
    )
    reference = pd.read_parquet(OPERATIONAL_REFERENCE_FILE)

    if len(orders) == 0:
        raise ValueError("No cleaned orders found.")

    # Assign a spatial template to each order deterministically.
    coord_sample = coordinates.sample(
        n=len(orders),
        replace=True,
        random_state=RANDOM_SEED,
    ).reset_index(drop=True)

    orders = pd.concat(
        [orders.reset_index(drop=True), coord_sample],
        axis=1,
    )

    # Define region-specific depots. These are synthetic but stable.
    depot_offsets = {
        "North": (-15, 15),
        "South": (15, -15),
        "East": (20, 10),
        "West": (-20, -10),
        "Central": (0, 0),
    }

    orders["depot_x"] = orders["customer_region"].map(
        lambda r: depot_offsets[r][0]
    )
    orders["depot_y"] = orders["customer_region"].map(
        lambda r: depot_offsets[r][1]
    )

    # Planar Euclidean distance, scaled to a realistic km range.
    raw_distance = np.sqrt(
        (orders["customer_x"] - orders["depot_x"]) ** 2
        + (orders["customer_y"] - orders["depot_y"]) ** 2
    )

    # Scale using a fixed, documented mapping.
    distance_km = 2.0 + (raw_distance / raw_distance.max()) * 45.0
    orders["distance_km"] = distance_km.round(2)

    # Sample weather from a realistic operational distribution.
    weather_choices = ["Clear", "Rainy", "Foggy", "Stormy", "Cold", "Hot"]
    weather_probs = [0.42, 0.20, 0.12, 0.08, 0.09, 0.09]
    orders["weather_condition"] = rng.choice(
        weather_choices,
        size=len(orders),
        p=weather_probs,
    )

    # Sample package weight from a log-normal distribution.
    orders["package_weight_kg"] = np.round(
        rng.lognormal(mean=0.7, sigma=0.6, size=len(orders)),
        2,
    )
    orders["package_weight_kg"] = orders["package_weight_kg"].clip(0.1, 30.0)

    # Sample carrier and vehicle from the logistics reference distributions.
    carrier_dist_file = OPERATIONAL_REFERENCE_FILE.with_suffix(".carrier_dist.parquet")
    vehicle_dist_file = OPERATIONAL_REFERENCE_FILE.with_suffix(".vehicle_dist.parquet")

    if not carrier_dist_file.exists() or not vehicle_dist_file.exists():
        raise FileNotFoundError(
            "Auxiliary carrier or vehicle distribution files not found. "
            "Run build_operational_reference.py first."
        )

    carrier_dist = pd.read_parquet(carrier_dist_file)
    vehicle_dist = pd.read_parquet(vehicle_dist_file)

    # Aggregate to one row per carrier, then build probabilities.
    carrier_agg = (
        carrier_dist
        .groupby("delivery_partner", dropna=True)["carrier_smoothed_weight"]
        .sum()
        .reset_index()
    )
    carrier_agg.columns = ["carrier", "weight"]
    carrier_agg = carrier_agg.dropna(subset=["carrier"])

    if carrier_agg.empty:
        raise ValueError("Carrier distribution is empty after aggregation.")

    carrier_choices = carrier_agg["carrier"].tolist()
    carrier_weights = carrier_agg["weight"].astype(float).values
    carrier_probs = carrier_weights / carrier_weights.sum()

    orders["carrier"] = rng.choice(
        carrier_choices,
        size=len(orders),
        p=carrier_probs,
    )

    # Same for vehicles.
    vehicle_agg = (
        vehicle_dist
        .groupby("vehicle_type", dropna=True)["vehicle_smoothed_weight"]
        .sum()
        .reset_index()
    )
    vehicle_agg.columns = ["vehicle_type", "weight"]
    vehicle_agg = vehicle_agg.dropna(subset=["vehicle_type"])

    if vehicle_agg.empty:
        raise ValueError("Vehicle distribution is empty after aggregation.")

    vehicle_choices = vehicle_agg["vehicle_type"].tolist()
    vehicle_weights = vehicle_agg["weight"].astype(float).values
    vehicle_probs = vehicle_weights / vehicle_weights.sum()

    orders["vehicle_type"] = rng.choice(
        vehicle_choices,
        size=len(orders),
        p=vehicle_probs,
    )

    candidate_rows = []

    for _, order in orders.iterrows():
        # Choose three distinct slot templates.
        slot_idx = rng.choice(
            len(slot_templates),
            size=N_CANDIDATE_SLOTS,
            replace=False,
        )
        candidates = slot_templates.iloc[slot_idx].copy()

        # Ensure at least one off-peak and one peak/near-peak option.
        if candidates["is_peak_slot"].sum() == 0:
            peak_candidates = slot_templates[
                slot_templates["is_peak_slot"] == 1
            ]
            candidates.iloc[-1] = peak_candidates.sample(
                n=1,
                random_state=int(order.name) if isinstance(order.name, int) else RANDOM_SEED,
            ).iloc[0]

        # Ensure at least one off-peak option.
        if candidates["is_peak_slot"].sum() == len(candidates):
            off_peak = slot_templates[
                slot_templates["is_peak_slot"] == 0
            ]
            candidates.iloc[0] = off_peak.sample(
                n=1,
                random_state=int(order.name) if isinstance(order.name, int) else RANDOM_SEED,
            ).iloc[0]

        # Delivery date: next day, ensuring positive lead time.
        delivery_date = order["order_date"] + pd.Timedelta(days=1)

        for candidate_number, (_, slot) in enumerate(candidates.iterrows(), start=1):
            slot_start = delivery_date + pd.Timedelta(
                hours=int(slot["slot_start_hour"])
            )

            lead_time_hours = (
                slot_start - order["order_date"]
            ).total_seconds() / 3600

            if not (MIN_LEAD_TIME_HOURS <= lead_time_hours <= MAX_LEAD_TIME_HOURS):
                continue

            candidate_rows.append(
                {
                    "order_id": order["order_id"],
                    "order_date": order["order_date"],
                    "customer_region": order["customer_region"],
                    "product_category": order["product_category"],
                    "shipping_mode": order["shipping_mode"],
                    "base_shipping_cost": order["shipping_cost"],
                    "order_weekday": order["order_weekday"],
                    "order_month": order["order_month"],
                    "is_weekend_order": order["is_weekend_order"],
                    "candidate_slot_id": candidate_number,
                    "slot_date": delivery_date,
                    "slot_start_hour": int(slot["slot_start_hour"]),
                    "slot_end_hour": int(slot["slot_end_hour"]),
                    "slot_duration_hours": int(slot["slot_duration_hours"]),
                    "is_peak_slot": int(slot["is_peak_slot"]),
                    "is_weekend_slot": int(delivery_date.dayofweek in [5, 6]),
                    "lead_time_hours": round(lead_time_hours, 2),
                    "customer_x": order["customer_x"],
                    "customer_y": order["customer_y"],
                    "depot_x": order["depot_x"],
                    "depot_y": order["depot_y"],
                    "distance_km": order["distance_km"],
                    "weather_condition": order["weather_condition"],
                    "package_weight_kg": order["package_weight_kg"],
                    "carrier": order["carrier"],
                    "vehicle_type": order["vehicle_type"],
                }
            )

    candidates_df = pd.DataFrame(candidate_rows)

    # Historical demand feature: prior 7-day order count by region and slot.
    candidates_df = candidates_df.sort_values(
        ["customer_region", "slot_start_hour", "order_date"]
    ).reset_index(drop=True)

    candidates_df["regional_slot_demand_7d"] = (
        candidates_df
        .groupby(["customer_region", "slot_start_hour"])["order_id"]
        .transform(lambda s: s.rolling(window=7, min_periods=1).count())
    )

    # Capacity and utilization are synthetic but constrained.
    candidates_df["slot_capacity"] = rng.integers(40, 121, size=len(candidates_df))
    candidates_df["slot_utilization_before_booking"] = np.round(
        rng.beta(2, 3, size=len(candidates_df)),
        3,
    )

    candidates_df["event_id"] = (
        candidates_df["order_id"].astype(str)
        + "_"
        + candidates_df["candidate_slot_id"].astype(str)
    )

    candidates_df.to_parquet(CANDIDATE_SLOTS_FILE, index=False)

    print(f"Generated {len(candidates_df):,} candidate-slot rows.")
    return candidates_df


if __name__ == "__main__":
    generate_candidate_slots()