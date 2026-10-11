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
  - Train: 70% (63,000 offers / 21,000 orders)
  - Validation: 15% (13,482 offers / 4,494 orders)
  - Test: 15% (13,518 offers / 4,506 orders)
- **Zero Leakage Invariants**:
  - Split boundary strictly preserves `order_id` grouping (an entire order's 3 candidate slots are within the same split).
  - Chronological ordering strictly maintained (`order_date` monotonically non-decreasing across splits).
  - No post-checkout target leaks: `delivery_date`, customer feedback, and post-delivery operational results are forbidden from features.
  - `lead_time_hours` investigated: Available at checkout ($24 + \text{slot\_start\_hour}$), zero temporal leakage.

## 3. Machine Learning Model & Audited Metrics
- **Model Pipeline**: `ml/artifacts/model_pipeline.joblib`
  - Preprocessor: Standard scaling for numeric features, One-Hot Encoding for categorical features (`handle_unknown='ignore'`).
  - Classifier: Tuned `XGBClassifier` with early stopping (41 estimators, max depth 4, learning rate 0.08, subsample 0.85).
  - Metadata Version: `xgb-v1.1.0`.
- **Audited Held-Out Test Split Metrics (100% Verified & Reproducible)**:
  - **Sample Size**: 13,518 offers across 4,506 orders (Positive Rate: 0.3333).
  - **ROC-AUC**: `0.7581` (strong discriminatory power across offered slots).
  - **PR-AUC**: `0.5843` (+0.2510 lift over 0.3333 random baseline).
  - **Brier Score**: `0.1811` (well-calibrated probabilities).
  - **Log Loss**: `0.5368`.
  - **Top-1 Choice Accuracy**: `66.51%` (2.0× higher than random choice $33.33\%$).
  - **Top-2 Choice Accuracy**: `90.92%` (vs $66.67\%$ random baseline).
  - **Mean Reciprocal Rank (MRR)**: `0.8174` (vs $0.6111$ random baseline).
  - **Choice-Set Log Loss**: `0.8691` (vs $1.0986$ uniform random baseline).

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
  - `GET /v1/model-info`: Pipeline version, 27 features, held-out test metrics, limitations.
  - `POST /v1/predict-slot`: Computes `p_booked` $\in [0, 1]$.
  - `POST /v1/recommend-price`: Evaluates candidate curve and returns dynamic price recommendation.
  - `GET /`: Interactive web dashboard console with live curve plotting.
- **Schema Resiliency**:
  - `slot_utilization_before_booking`: Auto-normalizes percentage inputs $>1.0$ (e.g. 85% $\rightarrow$ 0.85).
  - `slot_end_hour`: Automatically clamped to $\min(\text{start}+2, 24)$ if invalid end window is supplied.
  - Pydantic 422 errors: Structured field errors parsed and presented cleanly to UI.

## 6. Test Suite & Validation
- **All 30 automated tests passing**:
  - `test_api.py`: 10 integration and edge-case tests.
  - `test_data_integrity.py`: 6 data leakage and schema integrity tests.
  - `test_model_pipeline.py`: 6 model loading, bounds, and choice set ranking tests.
  - `test_pricing_policy.py`: 7 boundary, context scenario variance, and anchoring tests.
  - `test_smoke.py`: 1 full end-to-end smoke test.
- **Dataset Validation**:
  - `python -m ml.features.validate_final_dataset` $\rightarrow$ PASS.
  - `python -m ml.features.validate_dataset_reliability` $\rightarrow$ PASS.
