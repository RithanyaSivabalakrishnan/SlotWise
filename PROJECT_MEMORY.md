# SlotWise — Project Memory & Architecture Record

_Last updated: October 2026 | Branch: main1 | Model: xgb-v2.0.0_

---

## 1. Project Overview & Operational Context

- **Name**: SlotWise
- **Goal**: Dynamic delivery-slot pricing and probability-of-choice prediction for e-commerce checkout.
- **Unit of Observation**: One row = one candidate delivery slot offered for an order (N = 3 candidate slots per order). Exactly one slot is selected (y=1) per order.
- **Dataset Lineage**:
  - Raw inputs: `E-Commerce Order Fulfillment Dataset`, `Delivery_Logistics.csv`, `XY.xlsx`, `TW.xlsx`
  - Processed dataset: `ml/data/processed/delivery_slot_choice_events.parquet` (90,000 rows, 30,000 orders)
  - Target: `slot_selected` in {0, 1}
  - Caveat: Semi-synthetic choice events derived from simulated utility functions. Performance metrics evaluate fidelity to the generating process, not real human behavioral patterns.

---

## 2. Chronological Splits & Data Leakage Prevention

- **Splits**:
  - Train:      ~70%  — 62,946 offers / 20,982 orders
  - Validation: ~15%  — 13,536 offers /  4,512 orders
  - Test:       ~15%  — 13,518 offers /  4,506 orders
- **Zero Leakage Invariants**:
  - Split boundary strictly preserves `order_id` grouping (all 3 candidate slots of an order stay in the same split).
  - Chronological ordering strictly maintained (`order_date` monotonically non-decreasing across splits).
  - No post-checkout target leaks: `delivery_date`, customer feedback, and post-delivery operational results are forbidden from features.
  - Within-order contrast features are computed **per-split independently** to avoid cross-split group statistic leakage.
  - `lead_time_hours` investigated: Available at checkout (24 + slot_start_hour), zero temporal leakage.

---

## 3. Machine Learning Model v2.0 & Audited Metrics

### Model Pipeline: `ml/artifacts/model_pipeline.joblib`

- **Preprocessor**: StandardScaler for numeric features, OneHotEncoder for categorical features (`handle_unknown='ignore'`).
- **Classifier**: Tuned `XGBClassifier` with early stopping.
  - Estimators: 46 (early stopped)
  - Max depth: 4
  - Learning rate: 0.08
  - Subsample: 0.90
  - Colsample_bytree: 0.85
- **Metadata Version**: `xgb-v2.0.0`
- **Total Features**: 33 (27 raw + 6 within-order contrast)

### Key v2 Innovation — Within-Order Contrast Features

These 6 features encode *relative slot attractiveness within the choice set* — the essence of discrete choice modelling. Computed per-split independently.

| Feature | Correlation with Target |
| --- | :---: |
| `is_latest_slot_in_order` | -0.410 (strongest) |
| `price_vs_order_mean` | -0.298 |
| `price_rank_in_order` | -0.256 |
| `is_earliest_slot_in_order` | -0.213 |
| `norm_price_in_order` | — |
| `hour_vs_order_max_hour` | — |

### Audited Held-Out Test Split Metrics (v2.0 — Verified & Reproducible)

- **Sample Size**: 13,518 offers across 4,506 orders (Positive Rate: 0.3333)
- **ROC-AUC**: `0.8443` (+0.0862 vs v1 `0.7581`)
- **PR-AUC**: `0.7074` (+0.1231 vs v1 `0.5843`; lift of +0.3741 over 0.3333 random baseline)
- **Brier Score**: `0.1363` (vs v1 `0.1811` — 24.7% improvement)
- **Log Loss**: `0.4333` (vs v1 `0.5368`)
- **Top-1 Choice Accuracy**: `73.90%` (vs v1 `66.51%` — +7.39 pp, +2.22x random baseline)
- **Top-2 Choice Accuracy**: `93.83%` (vs v1 `90.92%`)
- **Mean Reciprocal Rank (MRR)**: `0.8592` (vs v1 `0.8174`)
- **Choice-Set Log Loss**: `0.7141` (vs v1 `0.8691` — substantial improvement)

### Feature List (config.py — FEATURES = RAW_MODEL_FEATURES + WITHIN_ORDER_FEATURES)

**RAW_MODEL_FEATURES (27)**:
`lead_time_hours`, `slot_start_hour`, `slot_end_hour`, `slot_duration_hours`, `is_peak_slot`, `is_weekend_slot`, `customer_region`, `product_category`, `shipping_mode`, `base_shipping_cost`, `order_weekday`, `order_month`, `is_weekend_order`, `distance_km`, `weather_condition`, `package_weight_kg`, `carrier`, `vehicle_type`, `regional_slot_demand_7d`, `slot_capacity`, `slot_utilization_before_booking`, `base_slot_price`, `peak_surcharge`, `weather_surcharge`, `slot_price`, `price_per_km`, `price_vs_region_slot_median`

**WITHIN_ORDER_FEATURES (6)**:
`price_vs_order_mean`, `price_rank_in_order`, `hour_vs_order_max_hour`, `is_latest_slot_in_order`, `is_earliest_slot_in_order`, `norm_price_in_order`

**FORBIDDEN_MODEL_FEATURES** (never included):
`delivery_date`, `delivery_days`, `delivery_status`, `customer_rating`, `actual_delivery_time_hours`, `selection_probability_latent`, `selected_slot_rank`, `simulated_delivery_status`, `estimated_failure_risk`, `order_id`, `event_id`, `candidate_slot_id`, `split`, `order_date`, `slot_date`, `customer_x`, `customer_y`, `depot_x`, `depot_y`

---

## 4. Transparent Dynamic Pricing Engine (`ml/pricing/recommender.py`)

- **Search Space**: Centered around current `slot_price` with +/-40% anchor band, bounded by [0.5 x base_cost, 2.5 x base_cost].
- **Multi-Factor Scoring Function**:
  `Score(p) = (p * P_hat(p)) * (P_hat(p) / P_hat(p_0))^0.85 * exp(gamma * (util - 0.5) * (p - p_0) / p_0) * (1 + 0.35 * Context_Reward)`
- **Operational Drivers**:
  - **Utilization Alignment**: Rewards premium surge pricing when capacity is scarce (>50%), rewards volume discounts when capacity is slack (<50%).
  - **Context Signals**: Peak hours (+8%), Stormy/Rainy weather (+6%), Urgent lead time (+7%), Distance recovery (+4%), Capacity scarcity (+8% / -6%).
- **Decision-Support Rationale**: Provides human-readable policy narratives explaining why a price adjustment is suggested.

---

## 5. API Contracts & Resiliency (`api/app.py`, `api/schemas.py`)

- **Endpoints**:
  - `GET /health` — Health status & version (`xgb-v2.0.0`).
  - `GET /v1/model-info` — Pipeline version, 33 features, held-out test metrics, limitations.
  - `POST /v1/predict-slot` — Computes `p_booked` in [0, 1] using 33-feature XGBoost v2.0.
  - `POST /v1/recommend-price` — Evaluates candidate curve and returns dynamic price recommendation.
  - `GET /` — Interactive web dashboard console with live curve plotting.
- **Schema Resiliency** (`api/schemas.py`):
  - `slot_utilization_before_booking`: Auto-normalizes percentage inputs >1.0 (e.g. 85 -> 0.85).
  - `slot_end_hour`: Automatically clamped to min(start+2, 24) if invalid end window is supplied.
  - Within-order contrast features: Optional with neutral defaults (`price_rank=2`, `norm_price=0.5`, others=0) for single-slot inference.
  - Pydantic 422 errors: Structured field errors parsed and presented cleanly to the dashboard UI.
- **Supported Categorical Values**:
  - Regions: `East`, `South`, `North`, `Central`, `West`
  - Categories: `Grocery`, `Fashion`, `Electronics`, `Home`, `Sports`, `Beauty`
  - Shipping modes: `Express`, `Standard`, `Same Day`
  - Weather: `Hot`, `Rainy`, `Cold`, `Clear`, `Stormy`, `Foggy`
  - Carriers: `blue dart`, `amazon logistics`, `ekart`, `shadowfax`, `dhl`, `xpressbees`, `delhivery`, `ecom express`, `fedex`
  - Vehicles: `bike`, `ev van`, `truck`, `van`, `scooter`, `ev bike`

---

## 6. Test Suite & Validation

- **All 30 automated tests passing**:
  - `test_api.py`: 10 integration and edge-case tests
  - `test_data_integrity.py`: 6 data leakage and schema integrity tests
  - `test_model_pipeline.py`: 6 model loading, bounds, and choice set ranking tests
  - `test_pricing_policy.py`: 7 boundary, context scenario variance, and anchoring tests
  - `test_smoke.py`: 1 full end-to-end smoke test
- **Dataset Validation**:
  - `python -m ml.features.validate_final_dataset` -> PASS
  - `python -m ml.features.validate_dataset_reliability` -> PASS

---

## 7. Configuration Reference (`ml/config.py`)

| Constant | Value |
| --- | --- |
| `RANDOM_SEED` | 42 |
| `N_CANDIDATE_SLOTS` | 3 |
| `SLOT_DURATIONS` | [2, 4] hours |
| `PEAK_START_HOUR` | 18 |
| `PEAK_END_HOUR` | 22 |
| `MIN_LEAD_TIME_HOURS` | 4 |
| `MAX_LEAD_TIME_HOURS` | 72 |
| `BASE_PRICE_FLOOR_MULTIPLIER` | 0.5 |
| `BASE_PRICE_CEILING_MULTIPLIER` | 2.5 |
| `PEAK_SURCHARGE` | 25.0 |
| `OFF_PEAK_DISCOUNT` | 10.0 |
| `WEATHER_SURCHARGE` | 12.0 |
| `PRICE_SENSITIVITY` | 0.035 |
| `LEAD_TIME_SENSITIVITY` | 0.012 |
| `PEAK_PREFERENCE` | 0.45 |
| `FAILURE_RISK_SENSITIVITY` | 1.20 |
| `UTILITY_NOISE_SCALE` | 0.35 |
| `VALIDATION_FRACTION` | 0.15 |
| `TEST_FRACTION` | 0.15 |

---

## 8. Deployment

- **Vercel**: Configured via `vercel.json`. Routes all non-static traffic to FastAPI.
- **Static**: Operations dashboard served from `api/static/index.html`.
- **Requirements**: See `requirements.txt` (pandas, numpy, pyarrow, scikit-learn, xgboost, shap, joblib, fastapi, uvicorn, pydantic, pytest, httpx).

---

## 9. Known Design Decisions & Gotchas

1. **lead_time_hours collinearity**: In this dataset, `lead_time_hours = 24 + slot_start_hour` for 100% of rows (r = 1.000). Feature ablation shows near-zero degradation on removal. Kept for interpretability.
2. **Contrast features at single-slot inference**: When only one slot is submitted (no sibling context), neutral defaults are used. The model degrades gracefully but loses the discrete-choice ranking signal.
3. **Probability calibration**: Model outputs `p_booked` in [0,1]. Brier score of 0.1363 confirms good calibration. Avoid isotonic/Platt recalibration unless Brier exceeds 0.20.
4. **Semi-synthetic disclaimer**: All API responses include a disclaimer. Do not use model predictions for real pricing decisions without real behavioral data.
5. **XGBoost version**: Requires `xgboost>=2.0.0`. Earlier versions may produce different results.
6. **Categorical encoding**: OneHotEncoder with `handle_unknown='ignore'` ensures graceful degradation on unseen categories.
