"""
Features that depend on more than one slot, or on training statistics.

Training and the API both call these functions. Keeping a single copy means the
model always sees features calculated, and rounded, in exactly the same way.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

# Rounding used when the model is trained. Serving must use the same value:
# a tree split can fall between -11.6667 and -11.67.
CONTRAST_DECIMALS = 4


def fit_region_slot_medians(train_df: pd.DataFrame) -> Dict[str, Any]:
    """Learn the median slot price per region and start hour, from training rows only."""
    medians = train_df.groupby(["customer_region", "slot_start_hour"])["slot_price"].median()
    return {
        "global_median": float(train_df["slot_price"].median()),
        "by_region_hour": {
            f"{region}|{int(hour)}": float(value)
            for (region, hour), value in medians.items()
        },
    }


def apply_region_slot_medians(df: pd.DataFrame, medians: Dict[str, Any]) -> pd.DataFrame:
    """Add price_vs_region_slot_median. Unseen region/hour pairs use the global median."""
    df = df.copy()
    keys = df["customer_region"].astype(str) + "|" + df["slot_start_hour"].astype(int).astype(str)
    reference = keys.map(medians["by_region_hour"]).fillna(medians["global_median"])
    df["price_vs_region_slot_median"] = (
        df["slot_price"].astype(float) - reference.astype(float)
    ).round(2)
    return df


def engineer_within_order_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare each slot with the other slots offered in the same order.

    Needs an order_id column and every slot of each order. Only uses rows from
    the same order, so nothing leaks between orders or splits.
    """
    df = df.copy()

    grp_price = df.groupby("order_id")["slot_price"]
    order_mean_price = grp_price.transform("mean")
    order_min_price = grp_price.transform("min")
    order_max_price = grp_price.transform("max")
    price_range = (order_max_price - order_min_price).clip(lower=1e-6)

    df["price_vs_order_mean"] = (df["slot_price"] - order_mean_price).round(CONTRAST_DECIMALS)
    df["price_rank_in_order"] = grp_price.rank(ascending=True, method="first")
    df["norm_price_in_order"] = (
        (df["slot_price"] - order_min_price) / price_range
    ).round(CONTRAST_DECIMALS)

    grp_hour = df.groupby("order_id")["slot_start_hour"]
    order_max_hour = grp_hour.transform("max")
    order_min_hour = grp_hour.transform("min")

    df["hour_vs_order_max_hour"] = (df["slot_start_hour"] - order_max_hour).astype(float)
    df["is_latest_slot_in_order"] = (df["slot_start_hour"] == order_max_hour).astype(float)
    df["is_earliest_slot_in_order"] = (df["slot_start_hour"] == order_min_hour).astype(float)

    return df


def build_choice_set_features(
    df: pd.DataFrame, medians: Optional[Dict[str, Any]] = None
) -> pd.DataFrame:
    """
    Calculate every price- and order-dependent feature for complete choice sets.
    Without saved medians, price_vs_region_slot_median keeps its supplied value.
    """
    df = df.copy()
    df["price_per_km"] = (df["slot_price"] / df["distance_km"].clip(lower=0.1)).round(3)
    if medians:
        df = apply_region_slot_medians(df, medians)
    return engineer_within_order_features(df)


def choice_probabilities(pipeline: Any, df: pd.DataFrame, features: List[str]) -> np.ndarray:
    """
    Probability of each slot being chosen, adding up to 1 within each order_id.
    Used by training, evaluation and the API, so all three report the same thing.
    """
    classifier = pipeline[-1] if hasattr(pipeline, "named_steps") else pipeline
    if hasattr(classifier, "choice_weights"):
        score = classifier.choice_weights(pipeline[:-1].transform(df[features]))
    else:
        score = pipeline.predict_proba(df[features])[:, 1]
    score = pd.Series(np.asarray(score, dtype=float), index=df.index)
    totals = score.groupby(df["order_id"]).transform("sum")
    return (score / totals.clip(lower=1e-12)).to_numpy()
