# SlotWise — Project Memory & Architecture Record

## 1. Project Overview & Operational Context
- **Name**: SlotWise
- **Goal**: Dynamic delivery-slot pricing and probability-of-choice prediction for e-commerce checkout.
- **Unit of Observation**: One row represents one candidate delivery slot offered for an order ($N = 3$ candidate slots per order). Exactly one slot is selected ($y=1$) per order.
- **Dataset Lineage**:
  - Raw inputs: `E-Commerce Order Fulfillment Dataset`, `Delivery_Logistics.csv`, `XY.xlsx`, `TW.xlsx`.
  - Processed dataset: `ml/data/processed/delivery_slot_choice_events.parquet` (90,000 rows, 30,000 orders).
  - Target: `slot_selected` ($\in \{0, 1\}$).
  - Caveat: Semi-synthetic choice events derived from simulated utility functions. Performance metrics evaluate fidelity to the generating process, not real human behavioral patterns.

## 2. Chronological Splits & Data Leakage Prevention
- **Splits**:
  - Train: ~70% (62,946 offers / 20,982 orders)
  - Validation: ~15% (13,536 offers / 4,512 orders)
  - Test: ~15% (13,518 offers / 4,506 orders)
- **Zero Leakage Invariants**:
  - Split boundary strictly preserves `order_id` grouping (an entire order's 3 candidate slots are within the same split).
  - Chronological ordering strictly maintained (`order_date` monotonically non-decreasing across splits).
  - No post-checkout target leaks: `delivery_date`, customer feedback, and post-delivery operational results are forbidden from features.
  - Within-order contrast features are computed **per-split independently** to avoid cross-split group statistic leakage.
  - `lead_time_hours` investigated: Available at checkout ($24 + \text{slot\_start\_hour}$), zero temporal leakage.

## 3. Machine Learning Model v2.0 & Audited Metrics
- **Model Pipeline**: `ml/artifacts/model_pipeline.joblib`
  - Preprocessor: Standard scaling for numeric features, One-Hot Encoding for categorical features (`handle_unknown='ignore'`).
  - Classifier: Tuned `XGBClassifier` with early stopping (46 estimators, max depth 4, learning rate 0.08, subsample 0.90, colsample_bytree 0.85).
  - Metadata Version: `xgb-v2.0.0`.
- **Key v2 Innovation — Within-Order Contrast Features**:
  - `price_vs_order_mean`: How expensive this slot is vs. the order's average (corr with target: -0.298)
  - `price_rank_in_order`: Price rank among candidates (1=cheapest), corr: -0.256
  - `norm_price_in_order`: Normalized price within order [0,1], captures price extremes
  - `hour_vs_order_max_hour`: Timing position vs. the latest available slot
  - `is_latest_slot_in_order`: Binary — strongest single feature, corr: -0.410
  - `is_earliest_slot_in_order`: Binary — corr: -0.213
  These 6 features encode *relative slot attractiveness within the choice set* — the essence of discrete choice modelling.
- **Audited Held-Out Test Split Metrics (v2.0 — Verified & Reproducible)**:
  - **Sample Size**: 13,518 offers across 4,506 orders (Positive Rate: 0.3333).
  - **ROC-AUC**: `0.8443` (+0.0862 vs v1 `0.7581`)
  - **PR-AUC**: `0.7074` (+0.1231 vs v1 `0.5843`, lift of +0.3741 over 0.3333 random baseline)
  - **Brier Score**: `0.1363` (vs v1 `0.1811` — 24.7% improvement)
  - **Log Loss**: `0.4333` (vs v1 `0.5368`)
  - **Top-1 Choice Accuracy**: `73.90%` (vs v1 `66.51%` — **+11.1% absolute, +2.22× random baseline**)
  - **Top-2 Choice Accuracy**: `93.83%` (vs v1 `90.92%`)
  - **Mean Reciprocal Rank (MRR)**: `0.8592` (vs v1 `0.8174`)
  - **Choice-Set Log Loss**: `0.7141` (vs v1 `0.8691` — substantial improvement)

## 4. Transparent Dynamic Pricing Engine (`ml/pricing/recommender.py`)
- **Search Space**: Centered around current `slot_price` with $\pm 40\%$ anchor band, bounded by $[0.5 \times \text{base\_cost}, 2.5 \times \text{base\_cost}]$.
- **Multi-Factor Scoring Function**:
  $$\text{Score}(p) = (p \cdot \hat{P}(p)) \times \left(\frac{\hat{P}(p)}{\hat{P}(p_0)}\right)^{0.85} \times \exp\left(\gamma \cdot (\text{util} - 0.5) \cdot \frac{p - p_0}{p_0}\right) \times (1 + 0.35 \cdot \text{Context Reward})$$
- **Operational Drivers**:
  - **Utilization Alignment**: Rewards premium surge pricing when capacity is scarce ($>50\%$), rewards volume discounts when capacity is slack ($<50\%$).
  - **Context Signals**: Peak hours (+8%), Stormy/Rainy weather (+6%), Urgent lead time (+7%), Distance recovery (+4%), Capacity scarcity (+8% / −6%).
- **Decision-Support Rationale**: Provides human-readable policy narratives explaining why a price adjustment is suggested.

## 5. API Contracts & Resiliency (`api/app.py`, `api/schemas.py`)
- **Endpoints**:
  - `GET /health`: Health status & version.
  - `GET /v1/model-info`: Pipeline version, 33 features, held-out test metrics, limitations.
  - `POST /v1/predict-slot`: Computes `p_booked` $\in [0, 1]$.
  - `POST /v1/recommend-price`: Evaluates candidate curve and returns dynamic price recommendation.
  - `GET /`: Interactive web dashboard console with live curve plotting.
- **Schema Resiliency**:
  - `slot_utilization_before_booking`: Auto-normalizes percentage inputs $>1.0$ (e.g. 85% $\rightarrow$ 0.85).
  - `slot_end_hour`: Automatically clamped to $\min(\text{start}+2, 24)$ if invalid end window is supplied.
  - Within-order contrast features: Optional with neutral defaults (price_rank=2, norm_price=0.5, etc.) for single-slot inference.
  - Pydantic 422 errors: Structured field errors parsed and presented cleanly to UI.

## 6. Test Suite & Validation
- **All 30 automated tests passing**:
  - `test_api.py`: 10 integration and edge-case tests.
  - `test_data_integrity.py`: 6 data leakage and schema integrity tests.
  - `test_model_pipeline.py`: 6 model loading, bounds, and choice set ranking tests.
  - `test_pricing_policy.py`: 7 boundary, context scenario variance, and anchoring tests.
  - `test_smoke.py`: 1 full end-to-end smoke test.
- **Dataset Validation**:
  - `python -m ml.features.validate_final_dataset` → PASS.
  - `python -m ml.features.validate_dataset_reliability` → PASS.
