"""
Transparent Dynamic Delivery Slot Price Recommendation Policy.

Evaluates candidate prices in a ±40% band around the current offered price
(hard-bounded by config multipliers on base_cost as guardrails).

Multi-factor scoring objective per candidate price p:
  score(p) = (p × prob(p))              ← expected revenue
             × (prob(p)/prob_anchor)^β  ← conversion-drop protection
             × exp(+γ × (u-0.5) × Δp%) ← utilization alignment
             × (1 + 0.35 × context_reward(p)) ← peak/weather/lead-time/distance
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
from ml.features.choice_set import CONTRAST_DECIMALS, build_choice_set_features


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


class SlotPriceRecommender:
    """
    Transparent price recommender using a multi-factor operational scoring policy.

    The candidate range is anchored around the current offered price (slot_price)
    at ±40%, further bounded by hard guardrails (base_cost × multipliers).
    Each candidate is scored using:
      1. Net expected revenue: p × prob(p)
      2. Conversion-drop protection: (prob(p)/prob_anchor)^1.8
      3. Utilization alignment: favour price increases when near-capacity,
         favour discounts when slack
      4. Contextual target: Gaussian reward peaking at ctx_factor × current_price
         driven by peak, weather, lead-time, and distance signals
    """

    _CONV_EXPONENT: float = 1.8   # conversion-drop penalty exponent
    _UTIL_GAMMA: float = 3.5       # utilization alignment strength
    _ANCHOR_BAND: float = 0.40     # ±40% from current price

    def __init__(self, pipeline: Any, region_medians: Optional[Dict[str, Any]] = None):
        self.pipeline = pipeline
        self.region_medians = region_medians

    # ------------------------------------------------------------------
    # Booking probabilities
    # ------------------------------------------------------------------
    def _predict_choice_sets(self, rows: pd.DataFrame) -> np.ndarray:
        """
        Predict for complete choice sets (rows sharing an order_id).
        Exactly one slot per order is chosen, so probabilities are scaled to
        add up to 1 within each order.
        """
        features = build_choice_set_features(rows, self.region_medians)
        raw = pd.Series(
            self.pipeline.predict_proba(features[MODEL_FEATURES])[:, 1], index=features.index
        )
        totals = raw.groupby(features["order_id"]).transform("sum")
        return (raw / totals.clip(lower=1e-12)).to_numpy()

    def predict_choice_set(self, slots: List[Dict[str, Any]]) -> List[float]:
        """Return the probability of each slot being chosen, in the order given."""
        rows = pd.DataFrame(slots)
        rows["order_id"] = 0
        return [float(p) for p in self._predict_choice_sets(rows)]

    def _probabilities_at(
        self,
        slot_data: Dict[str, Any],
        prices: List[float],
        other_slots: Optional[List[Dict[str, Any]]],
    ) -> np.ndarray:
        """Booking probability of slot_data at each price."""
        if other_slots:
            # Each test price is its own small order: this slot plus its rivals.
            rows = pd.DataFrame(
                [
                    {**slot, "order_id": i}
                    for i, price in enumerate(prices)
                    for slot in ({**slot_data, "slot_price": price}, *other_slots)
                ]
            )
            return self._predict_choice_sets(rows)[:: 1 + len(other_slots)]

        # Single slot: shift the supplied comparisons by the price change.
        # Price rank and normalised price cannot be updated without the rivals.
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
        for col in MODEL_FEATURES:
            if col not in rows.columns:
                raise ValueError(f"Missing required feature for model evaluation: '{col}'")
        return self.pipeline.predict_proba(rows[MODEL_FEATURES])[:, 1]

    # ------------------------------------------------------------------
    # Context factor from operational signals
    # ------------------------------------------------------------------
    def _context_factor(self, slot_data: Dict[str, Any]) -> float:
        """
        Returns a price-adjustment multiplier in [0.70, 1.45] based on:
        - Peak slot: +8%    (demand premium)
        - Stormy/Rainy/Foggy: +6%  (weather surcharge)
        - Lead time < 12 h: +7%    (urgency surcharge)
        - Lead time > 60 h: -5%    (stimulate far-future bookings)
        - Distance > 30 km: +4%    (long-haul cost recovery)
        - Utilization > 0.75: +8%  (near-capacity: scarcity premium)
        - Utilization < 0.25: -6%  (slack: stimulate at lower price)
        """
        factor = 1.0

        is_peak = int(slot_data.get("is_peak_slot", 0))
        weather = str(slot_data.get("weather_condition", "Clear"))
        lead_time = float(slot_data.get("lead_time_hours", 24.0))
        distance_km = float(slot_data.get("distance_km", 10.0))
        utilization = float(slot_data.get("slot_utilization_before_booking", 0.5))

        if is_peak:
            factor *= 1.08
        if weather in ("Stormy", "Rainy", "Foggy"):
            factor *= 1.06
        if lead_time < 12.0:
            factor *= 1.07
        elif lead_time > 60.0:
            factor *= 0.95
        if distance_km > 30.0:
            factor *= 1.04
        if utilization > 0.75:
            factor *= 1.08  # High capacity scarcity -> scarcity premium
        elif utilization < 0.25:
            factor *= 0.94  # Slack capacity -> discount to stimulate volume

        return float(np.clip(factor, 0.70, 1.45))

    # ------------------------------------------------------------------
    # Main recommendation method
    # ------------------------------------------------------------------
    def recommend_price(
        self,
        slot_data: Dict[str, Any],
        config: Optional[PricingPolicyConfig] = None,
        other_slots: Optional[List[Dict[str, Any]]] = None,
    ) -> PriceRecommendationResult:
        """
        Evaluate candidate prices and recommend the one with the highest
        multi-factor operational score.

        Pass other_slots (the rival slots shown to the customer) for accurate
        probabilities. Without them the result is an approximation.
        """
        if config is None:
            config = PricingPolicyConfig()

        # --- Validate inputs ------------------------------------------------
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

        # --- Candidate price range anchored on current_price ----------------
        hard_floor = max(1.0, round(base_cost * config.min_price_multiplier, 2))
        hard_ceiling = round(base_cost * config.max_price_multiplier, 2)

        anchor_floor = max(hard_floor, round(current_price * (1.0 - self._ANCHOR_BAND), 2))
        anchor_ceiling = min(hard_ceiling, round(current_price * (1.0 + self._ANCHOR_BAND), 2))

        # Guarantee a non-degenerate range
        if anchor_floor >= anchor_ceiling:
            anchor_floor = max(hard_floor, round(current_price * 0.85, 2))
            anchor_ceiling = min(hard_ceiling, round(current_price * 1.20, 2))
        if anchor_floor >= anchor_ceiling:
            anchor_floor, anchor_ceiling = hard_floor, hard_ceiling
        if anchor_floor >= anchor_ceiling:
            raise ValueError(f"Invalid price bounds: min {anchor_floor} >= max {anchor_ceiling}.")

        candidate_prices = np.linspace(anchor_floor, anchor_ceiling, config.n_steps).round(2).tolist()
        # Only offer the current price as an option if it respects the limits.
        price_within_limits = anchor_floor <= current_price <= anchor_ceiling
        if price_within_limits:
            candidate_prices.append(current_price)
        candidate_prices = sorted(set(candidate_prices))

        # --- Predict probabilities ------------------------------------------
        # The current price goes last: it is always scored for comparison, even
        # when it is outside the limits and cannot be recommended.
        slot_data = {**slot_data, "slot_price": current_price, "distance_km": distance_km}
        all_probabilities = self._probabilities_at(
            slot_data, [*candidate_prices, current_price], other_slots
        )
        probabilities = all_probabilities[:-1]
        anchor_prob = max(float(all_probabilities[-1]), 1e-6)

        # --- Context factor -------------------------------------------------
        ctx_factor = self._context_factor(slot_data)
        target_price = current_price * ctx_factor

        # --- Score candidates -----------------------------------------------
        curve_points: List[PriceCandidatePoint] = []
        best_price = current_price
        best_score = -float("inf")
        best_prob = anchor_prob
        current_prob = anchor_prob

        for p, prob in zip(candidate_prices, probabilities):
            prob = float(prob)
            expected_rev = p * prob

            # 1. Conversion-drop protection
            conv_retention = (prob / anchor_prob) ** self._CONV_EXPONENT

            # 2. Utilization alignment
            #    If utilization > 0.5 (scarce/congested), encourage premium pricing (rel_change > 0).
            #    If utilization < 0.5 (slack/idle), encourage discounting (rel_change < 0) to fill capacity.
            rel_change = (p - current_price) / max(current_price, 1.0)
            util_alignment = float(np.exp(self._UTIL_GAMMA * (utilization - 0.5) * rel_change))

            # 3. Context reward: Gaussian peak at ctx_factor × current_price
            dist_to_target = abs(p - target_price) / max(current_price, 1.0)
            context_reward = float(np.exp(-4.0 * dist_to_target))

            operational_score = (
                expected_rev
                * conv_retention
                * util_alignment
                * (1.0 + 0.35 * context_reward)
            )

            point = PriceCandidatePoint(
                price=float(p),
                predicted_probability=float(round(prob, 4)),
                expected_revenue=float(round(expected_rev, 2)),
                operational_score=float(round(operational_score, 4)),
            )
            curve_points.append(point)

            if operational_score > best_score:
                best_score = operational_score
                best_price = p
                best_prob = prob

        # --- Build transparent explanation ----------------------------------
        util_pct = int(utilization * 100)
        curr_prob_pct = round(current_prob * 100, 1)
        best_prob_pct = round(best_prob * 100, 1)
        diff = round(best_price - current_price, 2)
        ctx_pct = round((ctx_factor - 1.0) * 100, 1)

        if diff > 0:
            direction_text = f"an increase of ${diff:.2f} over current price"
        elif diff < 0:
            direction_text = f"a discount of ${abs(diff):.2f} below current price"
        else:
            direction_text = "maintaining current price"

        # Collect which signals fired
        is_peak = int(slot_data.get("is_peak_slot", 0))
        weather = str(slot_data.get("weather_condition", "Clear"))
        lead_time = float(slot_data.get("lead_time_hours", 24.0))

        context_parts = []
        if is_peak:
            context_parts.append("peak hours (+8%)")
        if weather in ("Stormy", "Rainy", "Foggy"):
            context_parts.append(f"{weather.lower()} weather (+6%)")
        if lead_time < 12.0:
            context_parts.append(f"urgent {lead_time:.0f} h lead time (+7%)")
        elif lead_time > 60.0:
            context_parts.append(f"long {lead_time:.0f} h lead time (-5%)")
        if distance_km > 30.0:
            context_parts.append(f"long distance {distance_km:.0f} km (+4%)")
        if utilization > 0.75:
            context_parts.append(f"near-capacity {util_pct}% (+8%)")
        elif utilization < 0.25:
            context_parts.append(f"slack capacity {util_pct}% (-6%)")

        context_str = (
            f" Operational signals: {', '.join(context_parts)} -> net context adjustment {ctx_pct:+.1f}%."
            if context_parts
            else f" Net context adjustment: {ctx_pct:+.1f}%."
        )

        limits_note = (
            ""
            if price_within_limits
            else f" The current price ${current_price:.2f} is outside the allowed limits."
        )

        explanation = (
            f"Evaluated {len(candidate_prices)} candidate prices within dynamic range "
            f"[${anchor_floor:.2f}, ${anchor_ceiling:.2f}] anchored on current price ${current_price:.2f}. "
            f"The policy recommends ${best_price:.2f} ({direction_text}), "
            f"projecting an estimated selection probability of {best_prob_pct}% "
            f"(vs {curr_prob_pct}% currently). "
            f"Pre-booking utilization is {util_pct}%. The multi-factor score balances "
            f"expected revenue, conversion retention, utilization alignment, and context rewards.{context_str}{limits_note}"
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
                "min_price": anchor_floor,
                "max_price": anchor_ceiling,
                "step_count": len(candidate_prices),
            },
            candidate_curve=curve_points,
            policy_explanation=explanation,
            decision_support_disclaimer=disclaimer,
            used_full_choice_set=bool(other_slots),
        )
