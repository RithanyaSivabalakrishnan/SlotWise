"""
Pydantic schemas for the SlotWise API.
Validates exact feature types, domain ranges, and categorical values.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


RegionType = Literal["East", "South", "North", "Central", "West"]
CategoryType = Literal["Grocery", "Fashion", "Electronics", "Home", "Sports", "Beauty"]
ShippingModeType = Literal["Express", "Standard", "Same Day"]
WeatherType = Literal["Hot", "Rainy", "Cold", "Clear", "Stormy", "Foggy"]
CarrierType = Literal[
    "blue dart",
    "amazon logistics",
    "ekart",
    "shadowfax",
    "dhl",
    "xpressbees",
    "delhivery",
    "ecom express",
    "fedex",
]
VehicleType = Literal["bike", "ev van", "truck", "van", "scooter", "ev bike"]


class SlotPredictionRequest(BaseModel):
    """
    Validated candidate slot feature schema for selection probability prediction.
    """
    lead_time_hours: float = Field(..., ge=1.0, le=168.0, description="Lead time in hours before slot start.")
    slot_start_hour: int = Field(..., ge=0, le=23, description="Hour of the day slot begins (0-23).")
    slot_end_hour: int = Field(..., ge=1, le=24, description="Hour of the day slot ends (1-24).")
    slot_duration_hours: int = Field(default=2, ge=1, le=12, description="Slot duration in hours.")
    is_peak_slot: int = Field(default=0, ge=0, le=1, description="Binary flag indicating peak slot (1) or off-peak (0).")
    is_weekend_slot: int = Field(default=0, ge=0, le=1, description="Binary flag indicating weekend delivery slot.")
    customer_region: RegionType = Field(default="Central", description="Customer destination region.")
    product_category: CategoryType = Field(default="Grocery", description="E-commerce product category.")
    shipping_mode: ShippingModeType = Field(default="Standard", description="Order fulfillment shipping mode.")
    base_shipping_cost: float = Field(..., gt=0.0, description="Historical base shipping cost in currency units.")
    order_weekday: int = Field(default=2, ge=0, le=6, description="Day of week of order placement (0=Monday, 6=Sunday).")
    order_month: int = Field(default=6, ge=1, le=12, description="Month of order placement (1-12).")
    is_weekend_order: int = Field(default=0, ge=0, le=1, description="Binary flag indicating order placed on weekend.")
    distance_km: float = Field(..., ge=0.1, le=1000.0, description="Fulfillment distance in kilometers.")
    weather_condition: WeatherType = Field(default="Clear", description="Predicted weather condition at delivery.")
    package_weight_kg: float = Field(default=2.0, gt=0.0, le=100.0, description="Package weight in kilograms.")
    carrier: CarrierType = Field(default="blue dart", description="Assigned logistics delivery partner.")
    vehicle_type: VehicleType = Field(default="bike", description="Delivery vehicle type.")
    regional_slot_demand_7d: float = Field(default=1.0, ge=0.0, description="7-day demand index for region and slot.")
    slot_capacity: int = Field(default=100, gt=0, description="Maximum package capacity for slot.")
    slot_utilization_before_booking: float = Field(
        default=0.5,
        ge=0.0,
        le=100.0,
        description="Capacity utilization (0.0–1.0 as ratio, or 0–100 as percentage — auto-normalised).",
    )
    base_slot_price: float = Field(..., gt=0.0, description="Base calculated slot price.")
    peak_surcharge: float = Field(default=0.0, ge=0.0, description="Surcharge applied for peak hours.")
    weather_surcharge: float = Field(default=0.0, ge=0.0, description="Surcharge applied for severe weather.")
    slot_price: float = Field(..., gt=0.0, description="Final price presented to customer.")
    price_per_km: float = Field(..., gt=0.0, description="Normalized price per kilometer.")
    price_vs_region_slot_median: float = Field(default=0.0, description="Price deviation from regional slot median.")

    # Within-order contrast features — represent relative slot attractiveness among the 3 candidates.
    # When predicting for a single slot (without sibling context), use neutral defaults.
    price_vs_order_mean: float = Field(
        default=0.0,
        description="Slot price minus the average price of the 3 candidates in this order."
    )
    price_rank_in_order: float = Field(
        default=2.0,
        ge=1.0, le=3.0,
        description="Price rank among candidates (1=cheapest, 3=most expensive)."
    )
    hour_vs_order_max_hour: float = Field(
        default=0.0,
        description="Slot start hour minus the latest slot's start hour in this order."
    )
    is_latest_slot_in_order: float = Field(
        default=0.0,
        ge=0.0, le=1.0,
        description="1 if this slot starts latest among the 3 candidates, else 0."
    )
    is_earliest_slot_in_order: float = Field(
        default=0.0,
        ge=0.0, le=1.0,
        description="1 if this slot starts earliest among the 3 candidates, else 0."
    )
    norm_price_in_order: float = Field(
        default=0.5,
        ge=0.0, le=1.0,
        description="Normalized slot price within the order: (price - min_price) / (max_price - min_price)."
    )

    @field_validator("slot_utilization_before_booking")
    @classmethod
    def normalise_utilization(cls, v: float) -> float:
        """Accept percentage inputs (e.g. 38.5 or 80) and convert to ratio."""
        if v > 1.0:
            v = v / 100.0
        return round(float(max(0.0, min(v, 1.0))), 6)

    @field_validator("slot_end_hour")
    @classmethod
    def validate_slot_window(cls, v: int, info: Any) -> int:
        """Auto-clamp slot_end_hour to be at least start_hour+1, never raise 422."""
        start = info.data.get("slot_start_hour")
        if start is not None and v <= start:
            v = min(start + 2, 24)  # default 2-hour window
        return v

    def to_model_features(self) -> Dict[str, Any]:
        """Convert validated schema into feature dictionary matching MODEL_FEATURES."""
        return self.model_dump()


# The model is trained on orders with exactly three offered slots.
SLOTS_PER_ORDER = 3
ORDER_LEVEL_FIELDS = ("customer_region", "shipping_mode", "base_shipping_cost", "distance_km")


def check_same_order(slots: List[SlotPredictionRequest]) -> None:
    """Slots offered together must describe the same customer order."""
    for field in ORDER_LEVEL_FIELDS:
        if len({getattr(slot, field) for slot in slots}) > 1:
            raise ValueError(f"All slots in one order must have the same {field}.")


class ChoiceSetRequest(BaseModel):
    """All slots offered to one customer. Comparison features are calculated by the server."""
    slots: List[SlotPredictionRequest] = Field(
        ..., min_length=SLOTS_PER_ORDER, max_length=SLOTS_PER_ORDER
    )

    @model_validator(mode="after")
    def validate_same_order(self) -> "ChoiceSetRequest":
        check_same_order(self.slots)
        return self


class ChoiceSetResponse(BaseModel):
    probabilities: List[float] = Field(..., description="Choice probability per slot, in request order. Adds up to 1.")
    most_likely_index: int = Field(..., description="Position of the most likely slot in the request.")
    model_version: str
    disclaimer: str


class SlotPredictionResponse(BaseModel):
    p_booked: float = Field(..., ge=0.0, le=1.0, description="Estimated probability customer selects this slot.")
    model_version: str = Field(..., description="Active production model identifier.")
    disclaimer: str = Field(..., description="Decision support notice for semi-synthetic model.")


class PriceCandidatePointSchema(BaseModel):
    price: float
    predicted_probability: float
    expected_revenue: float
    operational_score: float


class PriceRecommendationRequest(BaseModel):
    slot: SlotPredictionRequest
    other_slots: Optional[List[SlotPredictionRequest]] = Field(
        default=None,
        min_length=SLOTS_PER_ORDER - 1,
        max_length=SLOTS_PER_ORDER - 1,
        description="The other two slots shown to the customer. Without them, results are approximate.",
    )
    min_price_multiplier: Optional[float] = Field(default=0.5, ge=0.1, le=2.0)
    max_price_multiplier: Optional[float] = Field(default=2.5, ge=1.0, le=5.0)
    n_steps: Optional[int] = Field(default=16, ge=5, le=50)

    @model_validator(mode="after")
    def validate_same_order(self) -> "PriceRecommendationRequest":
        if self.other_slots:
            check_same_order([self.slot, *self.other_slots])
        return self


class OrderSlotPrice(BaseModel):
    current_price: float
    recommended_price: float
    current_probability: float
    recommended_probability: float


class OrderPricesResponse(BaseModel):
    slots: List[OrderSlotPrice] = Field(..., description="One entry per slot, in request order.")
    average_price: float = Field(..., description="Average of the recommended prices.")
    current_expected_revenue: float
    recommended_expected_revenue: float
    model_version: str
    disclaimer: str


class PriceRecommendationResponse(BaseModel):
    recommended_price: float
    current_price: float
    current_probability: float
    recommended_probability: float
    evaluated_range: Dict[str, float]
    candidate_curve: List[PriceCandidatePointSchema]
    policy_explanation: str
    decision_support_disclaimer: str
    model_version: str
    used_full_choice_set: bool = Field(
        default=False, description="True when the other offered slots were used in the calculation."
    )


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


class ModelInfoResponse(BaseModel):
    model_version: str
    winning_model: str
    is_calibrated: bool
    feature_count: int
    features: List[str]
    created_at_utc: str
    test_metrics: Dict[str, Any]
    synthetic_data_limitation: str
