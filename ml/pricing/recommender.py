"""
Transparent delivery slot pricing policy.

The policy moves price between the slots of one order and keeps their average price
the same. This matters: the simulated customers always choose one of the offered
slots, so the data cannot show how many people would leave if every price went up.
Raising all prices would look like free revenue, and the policy must not claim it.

Each set of prices is scored by one formula:

  score = expected revenue - CAPACITY_WEIGHT x average price x expected fullness

  expected revenue  = sum over slots of (chance of being chosen x price)
  expected fullness = sum over slots of (chance of being chosen x utilisation)

CAPACITY_WEIGHT is chosen by ml.evaluation.simulate_pricing, not by hand.

One business rule sits on top: a slot that is already nearly full is never made cheaper.
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from ml.config import (
    BASE_PRICE_CEILING_MULTIPLIER,
    BASE_PRICE_FLOOR_MULTIPLIER,
    CAPACITY_WEIGHT,
    MAX_PRICE_CHANGE,
    MODEL_FEATURES,
    NEARLY_FULL,
)
from ml.features.choice_set import (
    CONTRAST_DECIMALS,
    build_choice_set_features,
    choice_probabilities,
)

# Assumed utilisation of rival slots when the caller does not describe them.
UNKNOWN_RIVAL_UTILIZATION = 0.5


class PricingPolicyConfig(BaseModel):
    min_price_multiplier: float = Field(
        default=BASE_PRICE_FLOOR_MULTIPLIER,
        ge=0.1,
        le=2.0,
        description="Minimum price multiplier applied to base shipping cost.",
    )
    max_price_multiplier: float = Field(
        default=BASE_PRICE_CEILING_MULTIPLIER,
        ge=1.0,
        le=5.0,
        description="Maximum price multiplier applied to base shipping cost.",
    )
    capacity_weight: float = Field(
        default=CAPACITY_WEIGHT,
        ge=0.0,
        le=5.0,
        description="How strongly to steer customers away from nearly full slots.",
    )
    n_steps: int = Field(
        default=16,
        ge=5,
        le=50,
        description="Number of candidate price points to evaluate across range.",
    )

    @field_validator("max_price_multiplier")
    @classmethod
    def validate_multipliers(cls, v: float, info: Any) -> float:
        min_mult = info.data.get("min_price_multiplier", 0.5)
        if v <= min_mult:
            raise ValueError("max_price_multiplier must be strictly greater than min_price_multiplier.")
        return v


class PriceCandidatePoint(BaseModel):
    price: float
    predicted_probability: float
    expected_revenue: float
    operational_score: float


class PriceRecommendationResult(BaseModel):
    recommended_price: float
    current_price: float
    current_probability: float
    recommended_probability: float
    evaluated_range: Dict[str, float]
    candidate_curve: List[PriceCandidatePoint]
    policy_explanation: str
    decision_support_disclaimer: str
    used_full_choice_set: bool = False


def policy_score(prices, probabilities, utilization, capacity_weight):
    """Score for one or many price sets. The last axis holds the slots of an order."""
    revenue = (probabilities * prices).sum(axis=-1)
    fullness = (probabilities * utilization).sum(axis=-1)
    return revenue - capacity_weight * prices.mean(axis=-1) * fullness


class SlotPriceRecommender:
    """Recommends prices for one slot, or for all the slots of one or more orders."""

    def __init__(self, pipeline: Any, region_medians: Optional[Dict[str, Any]] = None):
        self.pipeline = pipeline
        self.region_medians = region_medians

    # ------------------------------------------------------------------
    # Booking probabilities
    # ------------------------------------------------------------------
    def _predict_choice_sets(self, rows: pd.DataFrame) -> np.ndarray:
        """Predict for complete choice sets (rows sharing an order_id)."""
        features = build_choice_set_features(rows, self.region_medians)
        return choice_probabilities(self.pipeline, features, MODEL_FEATURES)

    def predict_choice_set(self, slots: List[Dict[str, Any]]) -> List[float]:
        """Return the probability of each slot being chosen, in the order given."""
        return [float(p) for p in self._predict_choice_sets(pd.DataFrame(slots).assign(order_id=0))]

    def _predict_single_slot(self, slot_data: Dict[str, Any], prices: np.ndarray) -> np.ndarray:
        """Approximate probabilities when the rival slots are unknown."""
        current_price = float(slot_data["slot_price"])
        distance_km = max(0.1, float(slot_data["distance_km"]))
        median = current_price - float(slot_data.get("price_vs_region_slot_median", 0.0))
        order_mean = current_price - float(slot_data.get("price_vs_order_mean", 0.0))
        rows = pd.DataFrame(
            [
                {
                    **slot_data,
                    "slot_price": price,
                    "price_per_km": round(price / distance_km, 3),
                    "price_vs_region_slot_median": round(price - median, 2),
                    "price_vs_order_mean": round(price - order_mean, CONTRAST_DECIMALS),
                }
                for price in prices
            ]
        )
        missing = [col for col in MODEL_FEATURES if col not in rows.columns]
        if missing:
            raise ValueError(f"Missing required features for model evaluation: {missing}")
        return self.pipeline.predict_proba(rows[MODEL_FEATURES])[:, 1]

    # ------------------------------------------------------------------
    # All slots of each order together
    # ------------------------------------------------------------------
    def recommend_order_prices(
        self,
        orders: pd.DataFrame,
        config: Optional[PricingPolicyConfig] = None,
        capacity_weights: Optional[List[float]] = None,
    ) -> List[np.ndarray]:
        """
        Best prices for complete three-slot orders. Rows of an order must be adjacent.

        Tries price changes of up to MAX_PRICE_CHANGE on two slots; the third slot
        absorbs the difference, so the order's average price never changes.
        Returns one (orders x 3) price array per capacity weight.
        """
        config = config or PricingPolicyConfig()
        weights = capacity_weights or [config.capacity_weight]
        current = orders["slot_price"].to_numpy(dtype=float).reshape(-1, 3)
        utilization = orders["slot_utilization_before_booking"].to_numpy(dtype=float).reshape(-1, 3)
        base_cost = orders["base_shipping_cost"].to_numpy(dtype=float).reshape(-1, 3)
        floor = base_cost * config.min_price_multiplier
        ceiling = base_cost * config.max_price_multiplier
        start = current.clip(floor, ceiling)

        steps = np.linspace(-MAX_PRICE_CHANGE, MAX_PRICE_CHANGE, 9)
        changes = np.array([(a, b) for a in steps for b in steps])
        prices = np.empty((len(start), len(changes), 3))
        prices[:, :, :2] = (start[:, None, :2] * (1 + changes)).round(2)
        prices[:, :, 2] = (start.sum(axis=1)[:, None] - prices[:, :, :2].sum(axis=2)).round(2)
        lowest = np.where(utilization >= NEARLY_FULL, start, start * (1 - MAX_PRICE_CHANGE))
        low = np.maximum(floor, lowest)[:, None, :] - 0.011
        high = np.minimum(ceiling, start * (1 + MAX_PRICE_CHANGE))[:, None, :] + 0.011
        allowed = ((prices >= low) & (prices <= high)).all(axis=2)

        rows = orders.iloc[np.repeat(np.arange(len(orders)).reshape(-1, 3), len(changes), axis=0).ravel()]
        rows = rows.reset_index(drop=True)
        rows["slot_price"] = prices.reshape(-1)
        rows["order_id"] = np.arange(len(rows)) // 3
        probabilities = self._predict_choice_sets(rows).reshape(prices.shape)

        results = []
        for weight in weights:
            score = policy_score(prices, probabilities, utilization[:, None, :], weight)
            best = np.where(allowed, score, -np.inf).argmax(axis=1)
            results.append(prices[np.arange(len(prices)), best])
        return results

    # ------------------------------------------------------------------
    # One slot
    # ------------------------------------------------------------------
    def recommend_price(
        self,
        slot_data: Dict[str, Any],
        config: Optional[PricingPolicyConfig] = None,
        other_slots: Optional[List[Dict[str, Any]]] = None,
    ) -> PriceRecommendationResult:
        """
        Recommend a price for one slot, assuming the rival slots move the other way so
        that the order's average price stays the same.

        Pass other_slots (the rival slots shown to the customer) for accurate
        probabilities. Without them the rivals are assumed to be average slots.
        """
        config = config or PricingPolicyConfig()
        base_cost = float(slot_data.get("base_shipping_cost", 100.0))
        current_price = float(slot_data.get("slot_price", base_cost))
        distance_km = max(0.1, float(slot_data.get("distance_km", 10.0)))
        utilization = float(slot_data.get("slot_utilization_before_booking", 0.5))

        if base_cost <= 0:
            raise ValueError("base_shipping_cost must be positive.")
        if current_price <= 0:
            raise ValueError("slot_price must be positive.")
        if not (0.0 <= utilization <= 1.0):
            raise ValueError("slot_utilization_before_booking must be between 0.0 and 1.0.")

        # --- Prices to try ---------------------------------------------------
        floor = max(1.0, round(base_cost * config.min_price_multiplier, 2))
        ceiling = round(base_cost * config.max_price_multiplier, 2)
        within_limits = floor <= current_price <= ceiling
        start = min(max(current_price, floor), ceiling)
        nearly_full = utilization >= NEARLY_FULL
        lowest = start if nearly_full else max(floor, round(start * (1 - MAX_PRICE_CHANGE), 2))
        highest = min(ceiling, round(start * (1 + MAX_PRICE_CHANGE), 2))
        options = set(np.linspace(lowest, highest, config.n_steps).round(2).tolist()) | {start}
        # The current price goes last. It is always scored for comparison, even when it
        # is outside the limits and cannot be recommended.
        tried = np.array([*sorted(options), current_price])

        # --- Rival slots -----------------------------------------------------
        slot = {**slot_data, "slot_price": current_price, "distance_km": distance_km}
        if other_slots:
            rival_now = np.array([float(s["slot_price"]) for s in other_slots])
            rival_utilization = np.array(
                [float(s["slot_utilization_before_booking"]) for s in other_slots]
            )
        else:
            order_mean = current_price - float(slot_data.get("price_vs_order_mean", 0.0))
            rival_now = np.full(2, (3 * order_mean - current_price) / 2)
            rival_utilization = np.full(2, UNKNOWN_RIVAL_UTILIZATION)
        rival_prices = np.maximum(
            rival_now - (tried[:, None] - current_price) / len(rival_now), 0.01
        )
        prices = np.column_stack([tried, rival_prices])

        # --- Probabilities and scores ----------------------------------------
        if other_slots:
            rows = pd.DataFrame(
                [
                    {**item, "slot_price": price, "order_id": i}
                    for i, price_set in enumerate(prices)
                    for item, price in zip((slot, *other_slots), price_set)
                ]
            )
            probabilities = self._predict_choice_sets(rows).reshape(prices.shape)
        else:
            own = self._predict_single_slot(slot, tried)
            probabilities = np.column_stack([own, (1 - own) / 2, (1 - own) / 2])

        scores = policy_score(
            prices, probabilities, np.array([utilization, *rival_utilization]), config.capacity_weight
        )
        revenue = (prices * probabilities).sum(axis=1)
        best = int(np.argmax(scores[:-1]))
        best_price, current_probability = float(tried[best]), float(probabilities[-1, 0])
        best_probability = float(probabilities[best, 0])

        # --- Explanation -----------------------------------------------------
        change = round(best_price - current_price, 2)
        if abs(change) < 0.01:
            action = f"Keep the price at ${best_price:.2f}."
        else:
            action = f"{'Raise' if change > 0 else 'Lower'} the price by ${abs(change):.2f} to ${best_price:.2f}."
        reasons = ["peak slot" if int(slot_data.get("is_peak_slot", 0)) else "off-peak slot"]
        reasons.append(f"{utilization * 100:.0f}% full before this booking")
        explanation = (
            f"{action} Evaluated {len(options)} prices from ${lowest:.2f} to ${highest:.2f}, keeping the "
            f"average price of the three slots unchanged. Estimated chance of being chosen: "
            f"{best_probability * 100:.1f}% (now {current_probability * 100:.1f}%). "
            f"Main factors: {', '.join(reasons)}."
        )
        if nearly_full:
            explanation += " This slot is nearly full, so its price is not reduced."
        if not other_slots:
            explanation += " The other two slots were not supplied, so they are assumed to be average."
        if not within_limits:
            explanation += f" The current price ${current_price:.2f} is outside the allowed limits."

        return PriceRecommendationResult(
            recommended_price=round(best_price, 2),
            current_price=round(current_price, 2),
            current_probability=round(current_probability, 4),
            recommended_probability=round(best_probability, 4),
            evaluated_range={"min_price": lowest, "max_price": highest, "step_count": len(options)},
            candidate_curve=[
                PriceCandidatePoint(
                    price=float(tried[k]),
                    predicted_probability=round(float(probabilities[k, 0]), 4),
                    expected_revenue=round(float(revenue[k]), 2),
                    operational_score=round(float(scores[k]), 4),
                )
                for k in range(len(tried) - 1)
            ],
            policy_explanation=explanation,
            decision_support_disclaimer=(
                "Decision support only, based on simulated customers. It does not predict real revenue "
                "or how many customers would leave because of a price."
            ),
            used_full_choice_set=bool(other_slots),
        )
