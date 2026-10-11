from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "ml" / "data" / "raw"
DATA_PROCESSED = ROOT / "ml" / "data" / "processed"
ARTIFACTS = ROOT / "ml" / "artifacts"

DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
ARTIFACTS.mkdir(parents=True, exist_ok=True)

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
TEST_METRICS_FILE = ARTIFACTS / "test_metrics.json"
FEATURE_IMPORTANCE_FILE = ARTIFACTS / "feature_importance.json"
EVALUATION_REPORT_FILE = ARTIFACTS / "evaluation_report.md"

MODEL_FEATURES = [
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

PEAK_SURCHARGE = 25.0
OFF_PEAK_DISCOUNT = 10.0
WEATHER_SURCHARGE = 12.0

PRICE_SENSITIVITY = 0.035
LEAD_TIME_SENSITIVITY = 0.012
PEAK_PREFERENCE = 0.45
FAILURE_RISK_SENSITIVITY = 1.20
UTILITY_NOISE_SCALE = 0.35

VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15