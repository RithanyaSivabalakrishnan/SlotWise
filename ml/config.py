from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "ml" / "data" / "raw"
DATA_PROCESSED = ROOT / "ml" / "data" / "processed"
ARTIFACTS = ROOT / "ml" / "artifacts"

try:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
except OSError:
    pass

RANDOM_SEED = 42

ECOM_FILE = DATA_RAW / "E-Commerce Order Fulfillment Dataset (50K Records).csv"
LOGISTICS_FILE = DATA_RAW / "Delivery_Logistics.csv"
XY_FILE = DATA_RAW / "XY.xlsx"
TW_FILE = DATA_RAW / "TW.xlsx"

BASE_ORDERS_FILE = DATA_PROCESSED / "base_orders.parquet"
VRP_TEMPLATE_FILE = DATA_PROCESSED / "vrp_templates.parquet"
OPERATIONAL_REFERENCE_FILE = DATA_PROCESSED / "operational_reference.parquet"
CANDIDATE_SLOTS_FILE = DATA_PROCESSED / "candidate_slots.parquet"
FINAL_DATASET_FILE = DATA_PROCESSED / "delivery_slot_choice_events.parquet"
GENERATION_METADATA_FILE = DATA_PROCESSED / "generation_metadata.json"

MODEL_PIPELINE_FILE = ARTIFACTS / "model_pipeline.joblib"
MODEL_METADATA_FILE = ARTIFACTS / "model_metadata.json"
REGION_MEDIANS_FILE = ARTIFACTS / "region_slot_medians.json"
TUNING_FILE = ARTIFACTS / "hyperparameter_tuning.json"
PRICING_SIMULATION_FILE = ARTIFACTS / "pricing_simulation.json"
TEST_METRICS_FILE = ARTIFACTS / "test_metrics.json"
FEATURE_IMPORTANCE_FILE = ARTIFACTS / "feature_importance.json"
EVALUATION_REPORT_FILE = ARTIFACTS / "evaluation_report.md"

# Base dataset features (available before within-order engineering)
RAW_MODEL_FEATURES = [
    "lead_time_hours",
    "slot_start_hour",
    "slot_end_hour",
    "slot_duration_hours",
    "is_peak_slot",
    "is_weekend_slot",
    "customer_region",
    "product_category",
    "shipping_mode",
    "base_shipping_cost",
    "order_weekday",
    "order_month",
    "is_weekend_order",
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
]

# Within-order contrast features (engineered at training/inference time per choice set)
WITHIN_ORDER_FEATURES = [
    "price_vs_order_mean",      # How expensive this slot is vs. the order's average
    "price_rank_in_order",      # Price rank (1=cheapest) among the 3 candidates
    "hour_vs_order_max_hour",   # Slot start hour minus the latest slot in the order
    "is_latest_slot_in_order",  # 1 if this slot starts latest among candidates
    "is_earliest_slot_in_order",# 1 if this slot starts earliest among candidates
    "norm_price_in_order",      # (slot_price - order_min_price) / (order_max_price - order_min_price + 1e-6)
]

MODEL_FEATURES = RAW_MODEL_FEATURES + WITHIN_ORDER_FEATURES

# The conditional logit uses only what plausibly differs between slots at checkout.
# Order-level facts (region, category, distance) are the same for all three slots,
# so they cannot change which one is chosen.
CONDITIONAL_LOGIT_FEATURES = [
    "price_vs_order_mean",
    "is_peak_slot",
    "lead_time_hours",
    "slot_utilization_before_booking",
]

CATEGORICAL_FEATURES = [
    "customer_region",
    "product_category",
    "shipping_mode",
    "weather_condition",
    "carrier",
    "vehicle_type",
]

NUMERIC_FEATURES = [f for f in MODEL_FEATURES if f not in CATEGORICAL_FEATURES]

TARGET = "slot_selected"

FORBIDDEN_MODEL_FEATURES = [
    "delivery_date",
    "delivery_days",
    "delivery_status",
    "customer_rating",
    "actual_delivery_time_hours",
    "selection_probability_latent",
    "selected_slot_rank",
    "simulated_delivery_status",
    "estimated_failure_risk",
    "order_id",
    "event_id",
    "candidate_slot_id",
    "split",
    "order_date",
    "slot_date",
    "customer_x",
    "customer_y",
    "depot_x",
    "depot_y",
]

N_CANDIDATE_SLOTS = 3
SLOT_START_HOUR = 8
SLOT_DURATIONS = [2, 4]

PEAK_START_HOUR = 18
PEAK_END_HOUR = 22

MIN_LEAD_TIME_HOURS = 4
MAX_LEAD_TIME_HOURS = 72

BASE_PRICE_FLOOR_MULTIPLIER = 0.5
BASE_PRICE_CEILING_MULTIPLIER = 2.5

# A recommendation may move a price by at most 20%, the range seen in the training data.
MAX_PRICE_CHANGE = 0.20

# A slot at least this full is never made cheaper.
NEARLY_FULL = 0.75

# Chosen by ml.evaluation.simulate_pricing on training-period orders.
CAPACITY_WEIGHT = 0.15

PEAK_SURCHARGE = 25.0
OFF_PEAK_DISCOUNT = 10.0
WEATHER_SURCHARGE = 12.0

# Each offered slot gets its own random discount or surcharge of up to 20%.
# Without it, price and peak hours always move together, so no model could
# tell "customers avoid high prices" apart from "customers like evenings".
PRICE_VARIATION = 0.20

# Design assumption, not measured from customers: paying 20% more than the
# average price cancels out the appeal of a peak slot (PEAK_PREFERENCE).
PRICE_SENSITIVITY = 1.1
LEAD_TIME_SENSITIVITY = 0.012
PEAK_PREFERENCE = 0.45
FAILURE_RISK_SENSITIVITY = 1.20
UTILITY_NOISE_SCALE = 0.35

VALIDATION_FRACTION = 0.075
TEST_FRACTION = 0.075