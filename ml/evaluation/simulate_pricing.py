"""
Compare pricing policies on simulated customers, and choose CAPACITY_WEIGHT.

Three policies are applied to the same orders:
  flat        - all three slots cost the same
  rule_based  - the fixed list price (peak +$25, off-peak -$10, bad weather +$12)
  model_based - SlotPriceRecommender, starting from the list price

Every policy has the same average price in every order, so a policy can only win by
moving price between slots, never by charging more overall. The policy sees only the
trained model. Outcomes are worked out with the simulator's own formula.

The weight is chosen on training-period orders and reported on test-period orders.
"""

import json
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from ml.config import (
    CAPACITY_WEIGHT,
    FINAL_DATASET_FILE,
    MODEL_PIPELINE_FILE,
    PRICE_SENSITIVITY,
    PRICING_SIMULATION_FILE,
    RANDOM_SEED,
    REGION_MEDIANS_FILE,
    UTILITY_NOISE_SCALE,
)
from ml.features.generate_prices_and_labels import list_price, observable_utility
from ml.pricing.recommender import SlotPriceRecommender

CANDIDATE_WEIGHTS = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
# Give up at most this share of the revenue gain to relieve nearly full slots.
MAX_GAIN_GIVEN_UP = 0.10
NEARLY_FULL = 0.75
N_TRAIN_ORDERS = 5000
N_TASTE_DRAWS = 300


def simulated_choice_shares(
    orders: pd.DataFrame, prices: np.ndarray, full_df: pd.DataFrame, price_sensitivity: float
) -> np.ndarray:
    """True chance of each slot being chosen at these prices, averaged over random taste."""
    utility = observable_utility(
        orders.assign(slot_price=prices.ravel()), full_df, price_sensitivity
    ).to_numpy().reshape(-1, 3)
    rng = np.random.default_rng(RANDOM_SEED)
    total = np.zeros_like(utility)
    for _ in range(N_TASTE_DRAWS):
        u = utility + rng.gumbel(0, UTILITY_NOISE_SCALE, utility.shape)
        weight = np.exp(u - u.max(axis=1, keepdims=True))
        total += weight / weight.sum(axis=1, keepdims=True)
    return total / N_TASTE_DRAWS


def outcomes(orders: pd.DataFrame, prices: np.ndarray, shares: np.ndarray) -> Dict[str, np.ndarray]:
    """Expected result of each order."""
    utilization = orders["slot_utilization_before_booking"].to_numpy().reshape(-1, 3)
    peak = orders["is_peak_slot"].to_numpy().reshape(-1, 3)
    return {
        "revenue_per_order": (shares * prices).sum(axis=1),
        "evening_share": (shares * peak).sum(axis=1),
        "nearly_full_share": (shares * (utilization >= NEARLY_FULL)).sum(axis=1),
    }


def difference(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    """Mean of a - b with a 95% interval, resampling whole orders."""
    rng = np.random.default_rng(RANDOM_SEED)
    delta = a - b
    means = [delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(1000)]
    return {
        "mean": round(float(delta.mean()), 4),
        "95_interval": [round(float(x), 4) for x in np.percentile(means, [2.5, 97.5])],
    }


def run_policies(
    orders: pd.DataFrame,
    full_df: pd.DataFrame,
    recommender: SlotPriceRecommender,
    weights: List[float],
    price_sensitivity: float = PRICE_SENSITIVITY,
) -> Dict[Any, Dict[str, np.ndarray]]:
    listed = list_price(orders).to_numpy().reshape(-1, 3)
    model_prices = recommender.recommend_order_prices(
        orders.assign(slot_price=listed.ravel()), capacity_weights=weights
    )
    policies: Dict[Any, np.ndarray] = {
        "flat": np.repeat(listed.mean(axis=1, keepdims=True), 3, axis=1),
        "rule_based": listed,
        **dict(zip(weights, model_prices)),
    }
    return {
        name: outcomes(
            orders, prices, simulated_choice_shares(orders, prices, full_df, price_sensitivity)
        )
        for name, prices in policies.items()
    }


def choose_weight(results: Dict[Any, Dict[str, np.ndarray]], weights: List[float]) -> float:
    """
    Largest weight that keeps at least 90% of the best revenue gain over flat pricing,
    without making evenings busier than flat pricing does.
    """
    flat = results["flat"]
    gain = {
        w: (results[w]["revenue_per_order"] - flat["revenue_per_order"]).mean()
        for w in weights
        if results[w]["evening_share"].mean() <= flat["evening_share"].mean()
    }
    best = max(gain.values())
    return max(w for w, g in gain.items() if g >= (1 - MAX_GAIN_GIVEN_UP) * best)


def means(result: Dict[str, np.ndarray]) -> Dict[str, float]:
    return {metric: round(float(values.mean()), 4) for metric, values in result.items()}


def simulate() -> Dict[str, Any]:
    full_df = pd.read_parquet(FINAL_DATASET_FILE).sort_values(
        ["order_date", "order_id", "slot_start_hour"], ignore_index=True
    )
    with open(REGION_MEDIANS_FILE, "r", encoding="utf-8") as f:
        recommender = SlotPriceRecommender(joblib.load(MODEL_PIPELINE_FILE), json.load(f))

    train = full_df[full_df["split"] == "train"].iloc[-3 * N_TRAIN_ORDERS:]
    train_results = run_policies(train, full_df, recommender, CANDIDATE_WEIGHTS)
    weight = choose_weight(train_results, CANDIDATE_WEIGHTS)
    print(f"Training period ({N_TRAIN_ORDERS:,} orders)")
    for name, result in train_results.items():
        print(f"   {name!s:<11} {means(result)}")
    print(f"Chosen capacity weight: {weight} (ml/config.py has {CAPACITY_WEIGHT})")

    test = full_df[full_df["split"] == "test"]
    test_results = run_policies(test, full_df, recommender, [weight])
    test_results["model_based"] = test_results.pop(weight)
    comparisons = {
        f"model_based_vs_{other}": {
            metric: difference(test_results["model_based"][metric], test_results[other][metric])
            for metric in test_results[other]
        }
        for other in ("flat", "rule_based")
    }
    print(f"\nTest period ({len(test) // 3:,} orders)")
    for name, result in test_results.items():
        print(f"   {name:<11} {means(result)}")
    for name, row in comparisons.items():
        print(f"   {name}: {row}")

    # What if real customers react to price less, or more, than the model learned?
    sensitivity = {}
    for factor in (0.5, 2.0):
        result = run_policies(test, full_df, recommender, [weight], PRICE_SENSITIVITY * factor)
        result["model_based"] = result.pop(weight)
        sensitivity[f"price_sensitivity_x{factor}"] = {n: means(r) for n, r in result.items()}
    print(f"\nIf customers are less or more price-sensitive: {json.dumps(sensitivity, indent=2)}")

    report = {
        "goal": "Highest revenue with the same average price per order, and evenings no busier than flat pricing",
        "weight_rule": "Largest weight keeping at least 90% of the best revenue gain, on training-period orders",
        "chosen_capacity_weight": weight,
        "training_period": {str(name): means(result) for name, result in train_results.items()},
        "test_period": {name: means(result) for name, result in test_results.items()},
        "test_period_differences": comparisons,
        "sensitivity_check": sensitivity,
        "limitations": (
            "Simulated customers always choose one of the three slots. The simulation cannot show "
            "customers leaving, delivery costs or real revenue."
        ),
    }
    with open(PRICING_SIMULATION_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    simulate()
