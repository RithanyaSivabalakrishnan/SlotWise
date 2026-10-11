"""
Transparent Dynamic Delivery Slot Price Recommendation Policy.
Evaluates candidate prices over a bounded configurable range using model-predicted
selection probabilities and operational context (utilization, base shipping cost).
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from ml.config import (
    BASE_PRICE_CEILING_MULTIPLIER,
    BASE_PRICE_FLOOR_MULTIPLIER,
    MODEL_FEATURES,
)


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
    n_steps: int = Field(
        default=15,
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


class SlotPriceRecommender:
    """
    Transparent price recommender that scores candidate prices based on
    predicted customer booking probability and operational utilization.
    """

    def __init__(self, pipeline: Any):
        self.pipeline = pipeline

    def recommend_price(
        self,
        slot_data: Dict[str, Any],
        config: Optional[PricingPolicyConfig] = None,
    ) -> PriceRecommendationResult:
        """
        Evaluate candidate prices for a slot and recommend the price that
        balances expected revenue and operational congestion.
        """
        if config is None:
            config = PricingPolicyConfig()

        # Validate core inputs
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

        # Compute price bounds
        min_price = max(1.0, round(base_cost * config.min_price_multiplier, 2))
        max_price = round(base_cost * config.max_price_multiplier, 2)

        if min_price >= max_price:
            raise ValueError(f"Invalid price bounds: min {min_price} >= max {max_price}.")

        # Generate candidate prices
        candidate_prices = np.linspace(min_price, max_price, config.n_steps).round(2).tolist()
        if current_price not in candidate_prices:
            candidate_prices.append(current_price)
            candidate_prices = sorted(list(set(candidate_prices)))

        # Build DataFrame with candidate prices
        records = []
        base_record = dict(slot_data)

        # Baseline region median proxy if relative feature exists
        region_median = float(slot_data.get("price_vs_region_slot_median", 0.0))
        implicit_median = current_price - region_median

        for p in candidate_prices:
            row = dict(base_record)
            row["slot_price"] = p
            row["price_per_km"] = round(p / distance_km, 3)
            row["price_vs_region_slot_median"] = round(p - implicit_median, 2)
            records.append(row)

        eval_df = pd.DataFrame(records)
        for col in MODEL_FEATURES:
            if col not in eval_df.columns:
                raise ValueError(f"Missing required feature for model evaluation: '{col}'")

        # Predict selection probabilities for all candidate prices
        X_eval = eval_df[MODEL_FEATURES]
        probabilities = self.pipeline.predict_proba(X_eval)[:, 1]

        # Score candidate prices
        curve_points: List[PriceCandidatePoint] = []
        best_price = current_price
        best_score = -float("inf")
        best_prob = 0.0
        current_prob = 0.0

        for p, prob in zip(candidate_prices, probabilities):
            expected_rev = p * prob
            # Operational capacity factor:
            # High utilization (u > 0.5): discount high probability to avoid overloading.
            # Low utilization (u < 0.5): boost high probability to fill empty slots.
            congestion_factor = 1.0 - 0.25 * (utilization - 0.5) * prob
            operational_score = expected_rev * congestion_factor

            point = PriceCandidatePoint(
                price=float(p),
                predicted_probability=float(round(prob, 4)),
                expected_revenue=float(round(expected_rev, 2)),
                operational_score=float(round(operational_score, 2)),
            )
            curve_points.append(point)

            if p == current_price:
                current_prob = float(prob)

            if operational_score > best_score:
                best_score = operational_score
                best_price = p
                best_prob = float(prob)

        # Construct transparent explanation
        util_pct = int(utilization * 100)
        curr_prob_pct = round(current_prob * 100, 1)
        best_prob_pct = round(best_prob * 100, 1)
        diff = round(best_price - current_price, 2)

        if diff > 0:
            direction_text = f"an increase of ${diff:.2f} over current price"
        elif diff < 0:
            direction_text = f"a discount of ${abs(diff):.2f} below current price"
        else:
            direction_text = "maintaining current price"

        explanation = (
            f"Evaluated {len(candidate_prices)} candidate prices within bounded range "
            f"[${min_price:.2f}, ${max_price:.2f}] based on base shipping cost ${base_cost:.2f}. "
            f"The policy recommends ${best_price:.2f} ({direction_text}), "
            f"projecting an estimated selection probability of {best_prob_pct}% "
            f"(vs {curr_prob_pct}% currently). "
            f"With pre-booking slot utilization at {util_pct}%, this recommendation balances expected "
            f"shipping revenue against logistics capacity constraints."
        )

        disclaimer = (
            "Transparent decision-support policy. Does not claim unconstrained global profit optimization "
            "as vehicle operational margins and full customer lifetime utility are simulated."
        )

        return PriceRecommendationResult(
            recommended_price=float(round(best_price, 2)),
            current_price=float(round(current_price, 2)),
            current_probability=float(round(current_prob, 4)),
            recommended_probability=float(round(best_prob, 4)),
            evaluated_range={
                "min_price": min_price,
                "max_price": max_price,
                "step_count": len(candidate_prices),
            },
            candidate_curve=curve_points,
            policy_explanation=explanation,
            decision_support_disclaimer=disclaimer,
        )
