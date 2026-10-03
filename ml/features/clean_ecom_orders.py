import numpy as np
import pandas as pd

from ml.config import (
    BASE_ORDERS_FILE,
    ECOM_FILE,
    RANDOM_SEED,
)

VALID_REGIONS = {"North", "South", "East", "West", "Central"}
VALID_MODES = {"Standard", "Express", "Same Day"}
VALID_STATUSES = {"Delivered", "Delayed", "Returned"}


def clean_ecom_orders() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    df = pd.read_csv(ECOM_FILE)
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    required = {
        "order_id",
        "customer_region",
        "product_category",
        "order_date",
        "ship_date",
        "delivery_date",
        "shipping_mode",
        "shipping_cost",
        "delivery_status",
        "delivery_days",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required e-commerce columns: {missing}")

    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["ship_date"] = pd.to_datetime(df["ship_date"], errors="coerce")
    df["delivery_date"] = pd.to_datetime(df["delivery_date"], errors="coerce")

    df["customer_region"] = df["customer_region"].str.title()
    df["shipping_mode"] = df["shipping_mode"].str.title()
    df["delivery_status"] = df["delivery_status"].str.title()

    df = df[
        df["customer_region"].isin(VALID_REGIONS)
        & df["shipping_mode"].isin(VALID_MODES)
        & df["delivery_status"].isin(VALID_STATUSES)
        & df["order_date"].notna()
        & df["ship_date"].notna()
        & df["delivery_date"].notna()
        & (df["shipping_cost"] > 0)
        & (df["delivery_days"] > 0)
        & (df["ship_date"] >= df["order_date"])
        & (df["delivery_date"] >= df["ship_date"])
    ].copy()

    df = df.drop_duplicates(subset=["order_id"]).reset_index(drop=True)

    # Historical delivery-risk proxy.
    # This is retained only for later business simulation, never as a
    # predictor of slot selection.
    df["historical_delayed_flag"] = (
        df["delivery_status"].eq("Delayed").astype(int)
    )

    df["order_weekday"] = df["order_date"].dt.dayofweek
    df["order_month"] = df["order_date"].dt.month
    df["is_weekend_order"] = (
        df["order_weekday"].isin([5, 6]).astype(int)
    )

    # Stable deterministic sampling of the project backbone.
    sample_size = min(30_000, len(df))
    df = df.sample(n=sample_size, random_state=RANDOM_SEED).reset_index(drop=True)

    df.to_parquet(BASE_ORDERS_FILE, index=False)
    print(f"Saved {len(df):,} cleaned orders to {BASE_ORDERS_FILE}")
    return df


if __name__ == "__main__":
    clean_ecom_orders()