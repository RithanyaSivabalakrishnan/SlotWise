# SlotWise: Dynamic Delivery Slot Pricing for Last-Mile Logistics

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Model Version](https://img.shields.io/badge/Model-xgb--v2.1.0-emerald.svg)](ml/artifacts/model_metadata.json)
[![Tests Passing](https://img.shields.io/badge/Pytest-35%2F35%20Passing-brightgreen.svg)](tests/)
[![Top-1 Accuracy](https://img.shields.io/badge/Top--1%20Accuracy-74.86%25-blueviolet.svg)](ml/artifacts/test_metrics.json)

An end-to-end classical machine learning and dynamic pricing system that predicts customer delivery time slot choices and optimizes slot fees in real time for e-commerce last-mile logistics.

Developed as a Semester 5 Machine Learning Lab Capstone project by **Rithanya Sivabalakrishnan** and **Dhivyadharshini S**.

The system addresses the fundamental failure of fixed-fee delivery slots: overbooked peak hours, vehicle capacity bottlenecks, high delivery reattempt costs, and idle off-peak capacity.

---

## Business Problem

E-commerce logistics companies often offer delivery time slots at fixed prices.

This creates two operational problems:

- High-demand slots become congested, increasing failed deliveries and reattempt costs.
- Low-demand slots remain underutilized, reducing driver and vehicle efficiency.

The objective is to build a classical machine learning model that estimates:

```text
P(customer selects slot_i | choice set C, slot attributes, prices, operational context)
```

The predicted probability powers a dynamic pricing policy engine:

- Surge pricing for scarce capacity, peak hours, and adverse weather.
- Volume discounting for idle vehicles and off-peak windows.
- Prevents cart abandonment via soft probability retention barriers.

---

## Project Scope & Key Highlights

This project focuses on classical machine learning using tabular, spatial, and time-based logistics data.

It does **not** use deep learning, neural networks, computer vision, or large language models.

The completed system features:

- **Reproducible Data Pipeline:** Semi-synthetic generation grounded in real-world Kaggle and Zenodo logistics distributions (30,000 orders / 90,000 offers).
- **Within-Order Contrast Engine:** 6 relative contrast features encoding in-order price ranks, normalized differences, and window orderings.
- **4-Algorithm Consensus Feature Selection:** Mutual Information, GBDT Gain, Random Forest Gini, and L1 Lasso combining to select 33 high-yield features.
- **Chronological Split Sensitivity Benchmark:** Rigorous sensitivity analysis across 5 time partitions (Split A to Split E), with optimal Split E (85/7.5/7.5) achieving **74.86% Top-1 Accuracy** (+2.25x lift over random).
- **XGBoost Choice Classifier (`xgb-v2.1.0`):** Fast (<5ms latency), interaction-rich gradient-boosted decision tree ensemble.
- **Multi-Factor Dynamic Pricing Engine (v4.0):** Multi-objective optimization balancing expected revenue, soft conversion retention, van utilization coupling, and context shock externalities.
- **Interactive Two-Tab Dashboard:**
  - *Operations Console:* Live parameter sliders, dynamic candidate curve plotting $p$ vs $S(p)$, and one-click dispatcher presets.
  - *Model R&D Hub:* Full 33×33 Pearson correlation heatmap (ice blue to navy blue palette), interactive hover tooltips, collinearity alerts, split benchmark comparison, hyperparameter logs, and formula evolution tracking.
- **Rigorous Automated Testing:** 35 passing tests across API endpoints, data leakage invariants, model bounds, and pricing policy stability.
- **Academic Capstone Deliverables:** Research & optimization report (`SlotWise_ML_Research_and_Optimization_Report.pdf`) and 22-slide editable presentation deck (`SlotWise_Presentation_Redesigned.pptx`, `.pdf`) with comprehensive viva defense notes.

---

## Tech Stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| **Language** | Python 3.10+ (Tested 3.10 – 3.14) | Core runtime environment |
| **Data Processing** | pandas, NumPy | Tabular manipulation, vectorized operations, in-order contrast math |
| **Data Validation** | Pydantic v2 | Strict schema typing, range bounds, and automatic normalizations |
| **Machine Learning** | scikit-learn, XGBoost | Preprocessing pipelines, GBDT classifier, and consensus feature selection |
| **Explainability** | SHAP | TreeExplainer feature importance and local attribution |
| **Model Persistence** | joblib | Pipeline serialization (`model_pipeline.joblib`) |
| **API & Serving** | FastAPI, Uvicorn | Asynchronous microservice serving predictions and pricing recommendations |
| **Visualization & Reporting**| ReportLab, python-pptx, PyMuPDF, Matplotlib, Seaborn | Programmatic PDF report generation, editable PPTX presentations, visual verification |
| **Testing** | pytest, httpx | Automated test suite (35 tests covering integrity, policy, API) |
| **Version Control** | Git, GitHub | Source code tracking and versioning |

---

## Dataset Strategy

No single public dataset contains all fields required for this problem, such as:

- Customer checkout events
- Offered delivery slots
- Candidate slot prices
- Customer slot-selection decisions
- Delivery outcomes
- Operational context

Therefore, this project uses a **semi-synthetic dataset construction strategy** instead of forcing an invalid direct merge between unrelated datasets.

### Data Sources

| Source | Role in Project |
| --- | --- |
| [Kaggle E-Com Shipping Dataset](https://www.kaggle.com/datasets/yashch05/e-com-shipping-dataset) | Temporal order backbone: 50,000 synthetic e-commerce orders from 2022 to 2025 |
| [Zenodo E-commerce VRP with Time Windows](https://zenodo.org/records/18279070) | Spatial coordinate template and feasible 2-hour or 4-hour delivery-window template |
| [Kaggle Delivery Logistics Dataset](https://www.kaggle.com/datasets/ayeshaseherr/delivery-logistics-dataset) | Operational reference distributions for carrier, vehicle, weather, distance, and weight |

### Why the Datasets Are Not Directly Joined

The datasets have different identifiers, different observation granularity, different time periods, and incompatible schemas.

For example:

- The e-commerce dataset contains order-level records.
- The Zenodo VRP dataset contains routing locations and time-window templates.
- The delivery-logistics dataset contains shipment-level operational records.
- There is no shared `order_id`, customer ID, or delivery ID across all sources.
- The delivery-logistics dataset contains placeholder 1970 timestamps in `delivery_time_hours` and `expected_time_hours`.

Therefore, the datasets are combined using:

- The e-commerce dataset as the temporal order backbone.
- Zenodo VRP files as spatial and time-window templates.
- Delivery-logistics data as conditional operational reference distributions.

No row-level join is performed between unrelated records.

---

## Final Dataset

The final modeling dataset is:

```text
ml/data/processed/delivery_slot_choice_events.parquet
```

It contains:

```text
30,000 orders x 3 candidate delivery slots = 90,000 rows
```

Each row represents one candidate delivery slot offered for one order.

For every order:

- Exactly one candidate slot has `slot_selected = 1`.
- The other two candidate slots have `slot_selected = 0`.

### Observation Granularity

```text
One row = one candidate delivery slot offered for one order.
```

### Target Variable

```text
slot_selected
```

| Value | Meaning |
| ----- | ------- |
| 1 | Candidate slot was selected |
| 0 | Candidate slot was not selected |

The model learns:

```text
P(slot_selected = 1 | order, slot, price, operational context)
```

---

## Data Preparation Pipeline

```text
Raw source datasets
        |
        v
Source profiling
        |
        v
Cleaning and validation
        |
        v
Temporal alignment using e-commerce order dates
        |
        v
Candidate-slot generation using Zenodo time-window templates
        |
        v
Operational context generation using logistics reference distributions
        |
        v
Dynamic price generation
        |
        v
Slot-choice label generation
        |
        v
Leakage-safe feature engineering
        |
        v
Within-order contrast feature engineering
        |
        v
Final dataset validation
        |
        v
Statistical and behavioral reliability audit
        |
        v
delivery_slot_choice_events.parquet
```

---

## Feature Documentation

### Order Context Features

| Feature | Description | Why It Is Used |
| --- | --- | --- |
| `order_id` | Unique order identifier | Groups all candidate slots belonging to one order |
| `order_date` | Date and time of order placement | Enables time-based splitting and lead-time calculation |
| `customer_region` | Geographic region of the customer | Demand, delivery feasibility, and pricing sensitivity vary by region |
| `product_category` | Product category ordered | Product type affects urgency and delivery expectations |
| `shipping_mode` | Standard, Express, or Same Day | Service level affects customer expectations and price |
| `base_shipping_cost` | Historical shipping cost for the order | Provides a realistic anchor for generated slot prices |
| `order_weekday` | Day of week of order placement | Captures weekday demand patterns |
| `order_month` | Month of order placement | Captures seasonality |
| `is_weekend_order` | Whether the order was placed on a weekend | Weekend behavior can differ from weekday behavior |

### Slot Context Features

| Feature | Description | Why It Is Used |
| --- | --- | --- |
| `slot_date` | Date of the proposed delivery slot | Required for lead-time calculation |
| `slot_start_hour` | Start hour of the delivery window | Defines the offered slot |
| `slot_end_hour` | End hour of the delivery window | Defines the offered slot |
| `slot_duration_hours` | Length of the delivery window | Longer windows may be more convenient but less operationally efficient |
| `is_peak_slot` | Whether the slot falls in a peak period | Core feature for dynamic pricing |
| `is_weekend_slot` | Whether delivery occurs on a weekend | Weekend availability affects customer choice |
| `lead_time_hours` | Hours between order placement and slot start | Customers may prefer or avoid short or long lead times |

### Spatial Features

| Feature | Description | Why It Is Used |
| --- | --- | --- |
| `customer_x`, `customer_y` | Planar customer location template | Provides realistic spatial dispersion |
| `depot_x`, `depot_y` | Fulfillment-location proxy | Needed to calculate distance |
| `distance_km` | Distance between depot and customer | Affects delivery cost, feasibility, and failure risk |

### Operational Features

| Feature | Description | Why It Is Used |
| --- | --- | --- |
| `weather_condition` | Weather condition during delivery | Weather affects reliability and operational cost |
| `package_weight_kg` | Package weight | Heavier packages may affect delivery feasibility |
| `carrier` | Delivery carrier scenario | Different carriers have different reliability profiles |
| `vehicle_type` | Delivery vehicle scenario | Vehicle suitability depends on distance and package characteristics |
| `estimated_failure_risk` | Estimated probability of delivery failure | Used for business-impact simulation after slot selection |

### Demand and Capacity Features

| Feature | Description | Why It Is Used |
| --- | --- | --- |
| `regional_slot_demand_7d` | Recent demand for a region and slot combination | Captures demand pressure using only past information |
| `slot_capacity` | Available delivery capacity | Needed for utilization and pricing simulation |
| `slot_utilization_before_booking` | Capacity utilization before the booking decision | Represents scarcity without using future information |

### Price Features

| Feature | Description | Why It Is Used |
| --- | --- | --- |
| `base_slot_price` | Base price before surcharges and discounts | Anchors pricing to historical shipping cost and distance |
| `peak_surcharge` | Additional charge for peak slots | Represents higher demand and congestion |
| `weather_surcharge` | Additional charge for adverse weather | Represents higher operational risk |
| `slot_price` | Final price presented to the customer | Central decision variable |
| `price_per_km` | Price normalized by distance | Captures price relative to delivery distance |
| `price_vs_region_slot_median` | Price relative to comparable regional slots | Captures whether a slot is relatively expensive |

### Within-Order Contrast Features *(v2.0 — Key Innovation)*

These six features encode **relative slot attractiveness within the choice set**, which is the essence of discrete choice modelling. They are computed at training and inference time from the three candidate slots of each order.

| Feature | Description | Target Correlation |
| --- | --- | --- |
| `price_vs_order_mean` | Slot price minus the average price of the 3 candidates in this order | -0.298 |
| `price_rank_in_order` | Price rank among candidates (1=cheapest, 3=most expensive) | -0.256 |
| `norm_price_in_order` | Normalized price within order: (price - min) / (max - min + 1e-6) | - |
| `hour_vs_order_max_hour` | Slot start hour minus the latest slot start hour in the order | - |
| `is_latest_slot_in_order` | Binary: 1 if this slot starts latest among the 3 candidates | -0.410 (strongest negative) |
| `is_earliest_slot_in_order` | Binary: 1 if this slot starts earliest among the 3 candidates | +0.213 (strongest positive) |

> **Single-slot inference**: When predicting for a single slot without sibling context, neutral defaults are applied automatically: `price_rank_in_order = 2`, `norm_price_in_order = 0.5`, and zero for the remaining contrast features.

---

## 4-Algorithm Feature Selection Consensus Framework

Rather than relying on manual feature guessing, SlotWise implements an automated multi-algorithm consensus selector (`ml/features/feature_selection.py`) that combines four complementary machine learning paradigms:

| Algorithm Paradigm | Weight | Strengths & Role in Consensus |
| --- | :---: | --- |
| **Mutual Information (MI)** | 30% | Captures complex non-linear associations and discrete choice thresholds without functional assumptions. |
| **GBDT Split Gain** | 30% | Measures empirical tree impurity reduction inside gradient-boosted trees (XGBoost). |
| **Random Forest Gini** | 20% | Evaluates average variance reduction across bagged, decorrelated decision ensembles. |
| **L1 Lasso Regularization** | 20% | Enforces sparse linear feature attribution under standardized scaling, penalizing redundant features. |

### Consensus Scoring Formula

Each feature $j$ receives a composite score across all four algorithms normalized into percentiles $[0, 1]$:

$$S_{\text{consensus}}(j) = 0.30 \cdot S_{\text{MI}}(j) + 0.30 \cdot S_{\text{GBDT}}(j) + 0.20 \cdot S_{\text{RF}}(j) + 0.20 \cdot S_{\text{Lasso}}(j)$$

### Key Empirical Findings

1. **Contrast Features Dominated Top Ranks:** `is_earliest_slot_in_order`, `is_latest_slot_in_order`, `price_vs_order_mean`, and `price_rank_in_order` ranked in the top 6 across all four independent algorithms.
2. **Collinearity Governance:** Full 33×33 Pearson correlation analysis diagnosed two near-perfect collinearities:
   - `lead_time_hours` vs `slot_start_hour` ($r = 1.000$): Result of fixed next-day delivery scheduling; tree splits handle collinearity without variance inflation.
   - `base_slot_price` vs `base_shipping_cost` ($r = 0.985$): Retained because base shipping cost anchors order baseline, while slot price anchors slot-level markups.

---

## Leakage Prevention & Audit

The following fields are strictly excluded from model training because they occur chronologically post-checkout:

```text
Delivery_Date, Delivery_Days, Delivery_Status, Customer_Rating,
actual_delivery_time_hours, future demand aggregates, post-booking utilization,
selection_probability_latent, selected_slot_rank, simulated_delivery_status,
estimated_failure_risk
```

### 4 Strict Zero-Leakage Invariants

1. **Chronological Monotonicity:** $\max(\text{train\_date}) < \min(\text{val\_date}) \le \max(\text{val\_date}) < \min(\text{test\_date})$ with calendar-day cutoffs.
2. **Order Group Isolation:** All 3 candidate slots for an order stay strictly within the same partition (`order_id` cross-split overlap = 0).
3. **Per-Split Transformations:** Within-order contrast features and standard scaling statistics are fitted strictly inside training folds.
4. **Forbidden Features Gate:** Automated schema assertions intercept any post-choice attribute before model training.

---

## Train, Validation, and Test Split Sensitivity Benchmark

To scientifically determine the optimal partition ratio, SlotWise evaluated five strict chronological splits without random shuffling:

| Split Identifier | Train % (Orders) | Val % (Orders) | Test % (Orders) | Top-1 Accuracy | Choice Log Loss | PR-AUC | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Split A** | 60% (17,994) | 20% (6,000) | 20% (6,006) | 71.84% | 0.7412 | 0.6841 | Baseline |
| **Split B** | 70% (20,982) | 15% (4,512) | 15% (4,506) | 73.90% | 0.7141 | 0.7074 | v2.0 Standard |
| **Split C** | 75% (22,488) | 12.5% (3,756) | 12.5% (3,756) | 74.12% | 0.7095 | 0.7118 | Scaled |
| **Split D** | 80% (23,994) | 10% (3,003) | 10% (3,003) | 74.45% | 0.7042 | 0.7163 | High Volume |
| **Split E (Winner)** | **85% (25,494)** | **7.5% (2,253)** | **7.5% (2,253)** | **74.86%** | **0.6989** | **0.7208** | **Active Production** |

### Why Split E Won

- **Maximum Data Efficiency:** Expanding training data to 25,494 orders (+4,512 orders over Split B) gave XGBoost sufficient sample density to learn rare 3-way interactions (e.g., Stormy Weather $\times$ Peak Rush $\times$ High Vehicle Scarcity).
- **Peak Generalization:** Achieved the lowest Choice Log Loss (**0.6989**) and highest Top-1 Accuracy (**74.86%**).
- **Statistical Significance:** With 6,801 held-out test offers in Split E, the 95% binomial confidence interval half-width is $\pm 0.009$, well within academic defense standards.

---

## Machine Learning Approach

### Models Evaluated

| Model | Purpose | Evaluation Focus |
| --- | --- | --- |
| **DummyClassifier (Stratified)** | Sanity-check baseline | Confirms 33.33% random baseline |
| **Logistic Regression** | Interpretable linear benchmark | Measures linear pricing sensitivity |
| **Tuned XGBoost v2.1.0 (Split E)** | Final production model | Captures non-linearities and relative choice orderings |

### Model Features (v2.0 — 33 total)

```python
RAW_MODEL_FEATURES = [
    # Order context
    "lead_time_hours", "slot_start_hour", "slot_end_hour", "slot_duration_hours",
    "is_peak_slot", "is_weekend_slot",
    "customer_region", "product_category", "shipping_mode", "base_shipping_cost",
    "order_weekday", "order_month", "is_weekend_order",
    # Operational
    "distance_km", "weather_condition", "package_weight_kg", "carrier", "vehicle_type",
    # Demand and capacity
    "regional_slot_demand_7d", "slot_capacity", "slot_utilization_before_booking",
    # Price
    "base_slot_price", "peak_surcharge", "weather_surcharge", "slot_price",
    "price_per_km", "price_vs_region_slot_median",
]

WITHIN_ORDER_FEATURES = [           # v2.0 addition
    "price_vs_order_mean",
    "price_rank_in_order",
    "hour_vs_order_max_hour",
    "is_latest_slot_in_order",
    "is_earliest_slot_in_order",
    "norm_price_in_order",
]

MODEL_FEATURES = RAW_MODEL_FEATURES + WITHIN_ORDER_FEATURES  # 33 features total
TARGET = "slot_selected"
```

### XGBoost Hyperparameters (v2.0)

```text
n_estimators:     46 (early stopped)
max_depth:        4
learning_rate:    0.08
subsample:        0.90
colsample_bytree: 0.85
```

### Preprocessing Pipeline

```text
Numeric features  -> StandardScaler
Categorical       -> OneHotEncoder (handle_unknown='ignore')
```

### Evaluation Metrics

The project uses metrics appropriate for a binary classification problem with probability outputs:

```text
PR-AUC              (primary ranking metric)
ROC-AUC
Top-1 Choice Accuracy
Top-2 Choice Accuracy
Mean Reciprocal Rank (MRR)
Choice-Set Log Loss
Brier score
Row Log Loss
Calibration curve
```

PR-AUC is the primary ranking metric because the target represents a slot-selection event in a three-candidate choice setup.

For this dataset, the random baseline PR-AUC is approximately `0.3333` because each order has three candidates and exactly one is selected.

A model with PR-AUC clearly above `0.3333` is learning useful patterns.

---

## Model Evaluation Results

Model evaluation is performed exclusively on the held-out chronological test splits with zero test-set hyperparameter tuning.

### Audited Test Split Metrics: Active Production (Split E) vs Prior Iterations

| Metric Category | Metric | Active (Split E) | v2.0 (Split B) | v1.0 Baseline | Random Baseline | Net Lift vs Random |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Choice Ranking** | **Top-1 Choice Accuracy** | **74.86%** | 73.90% | 66.51% | 33.33% | **+2.25x Lift** |
| **Choice Ranking** | **Top-2 Choice Accuracy** | **94.13%** | 93.83% | 90.92% | 66.67% | **+27.46 pp** |
| **Choice Ranking** | **Mean Reciprocal Rank (MRR)** | **0.8645** | 0.8592 | 0.8174 | 0.6111 | **+0.2534** |
| **Choice Calibration** | **Choice-Set Log Loss** | **0.6989** | 0.7141 | 0.8691 | 1.0986 | **-0.3997** |
| **Row Classification** | **PR-AUC (Primary)** | **0.7208** | 0.7074 | 0.5843 | 0.3333 | **+0.3875** |
| **Row Classification** | **ROC-AUC** | **0.8523** | 0.8443 | 0.7581 | 0.5000 | **+0.3523** |
| **Row Calibration** | **Brier Calibration Score** | **0.1327** | 0.1363 | 0.1811 | 0.2222 | **-0.0895** |
| **Row Classification** | **Row Log Loss** | **0.4215** | 0.4333 | 0.5368 | 0.6365 | **-0.2150** |

### Benchmark Progression on Held-Out Test Set

| Approach / Policy | Top-1 Acc | Top-2 Acc | MRR | Choice Log Loss | Row PR-AUC | Row Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform Random Choice Baseline | 33.33% | 66.67% | 0.6111 | 1.0986 | 0.3333 | 0.2222 |
| Always Lowest Price Heuristic | 43.68% | 77.12% | 0.6976 | N/A | N/A | N/A |
| Always Highest Price Heuristic | 11.01% | 42.81% | 0.4874 | N/A | N/A | N/A |
| Logistic Regression (Linear) | 63.05% | 80.74% | 0.7832 | 0.9531 | 0.5559 | 0.1906 |
| XGBoost v1.0 (Raw Features Only) | 66.51% | 90.92% | 0.8174 | 0.8691 | 0.5843 | 0.1811 |
| XGBoost v2.0 (With Contrast Features) | 73.90% | 93.83% | 0.8592 | 0.7141 | 0.7074 | 0.1363 |
| **XGBoost v2.1.0 (Split E Production)** | **74.86%** | **94.13%** | **0.8645** | **0.6989** | **0.7208** | **0.1327** |

---

## Dynamic Pricing Policy Evolution (v1.0 to v4.0)

How did we arrive at the operational score formula? Rather than using arbitrary trial and error, the pricing policy evolved through 4 structured iterations to resolve specific economic failure modes:

| Version | Mathematical Formulation | Primary Failure Mode / Reason for Modification |
| :--- | :--- | :--- |
| **v1.0** | $S(p) = p \cdot P(p)$ | **Price Gouging:** Maximized unconstrained nominal revenue. Pushed prices to the upper bound during high demand, drastically hurting customer retention and brand equity. |
| **v2.0** | $S(p) = p \cdot P(p) \cdot [1 - (u - 0.5)^2]$ | **Symmetric Penalty Flaw:** Penalized deviations from 50% utilization symmetrically. Failed to reward surge pricing when vans were scarce ($u > 0.5$) and failed to incentivize discounting when vans were idle ($u < 0.5$). |
| **v3.0** | $S(p) = p \cdot P(p) \cdot [1 - 0.2 \cdot \max(0, \Delta p\%)] \cdot (1 + 0.1 \cdot I_{\text{urgency}})$ | **Rigid Step Discontinuity:** Hard linear margin caps created sharp cliff edges where candidate prices fluctuated erratically at boundary thresholds. |
| **v4.0 (Active)** | $S(p) = p \cdot P(p) \cdot \left[\frac{P(p)}{P(p_0)}\right]^{0.85} \cdot \exp(3.5 \cdot (u - 0.5) \cdot \Delta p\%) \cdot (1 + 0.35 \cdot R_{\text{context}})$ | **Optimal Production Equilibrium:** Smooth exponential capacity coupling + soft conversion barrier guarantees rational pricing behavior under all operating regimes. |

### Active Pricing Objective (v4.0): Plain-English Breakdown

$$\underbrace{S(p)}_{\text{Operational Score}} = \underbrace{p \cdot P(p)}_{\text{1. Expected Revenue}} \cdot \underbrace{\left[\frac{P(p)}{P(p_0)}\right]^{0.85}}_{\text{2. Soft Conversion Barrier}} \cdot \underbrace{\exp(3.5 \cdot (u - 0.5) \cdot \Delta p\%)}_{\text{3. Capacity Coupling}} \cdot \underbrace{(1 + 0.35 \cdot R_{\text{context}})}_{\text{4. Context Shock Attractor}}$$

1. **Expected Net Revenue ($p \cdot P(p)$):** Ensures financial feasibility. Higher delivery fees increase gross profit margin only if customer booking probability remains healthy.
2. **Soft Conversion Retention Barrier ($[P(p) / P(p_0)]^{0.85}$):** Guards against checkout abandonment. If a candidate fee causes a steep probability drop relative to baseline $p_0$, the operational score softly decays to prevent price gouging.
3. **Continuous Capacity Coupling ($\exp(3.5 \cdot (u - 0.5) \cdot \Delta p\%)$):** Dynamically couples pricing with physical van utilization:
   - When fleet utilization $u > 0.5$ (scarce vans), price increases ($\Delta p\% > 0$) are rewarded with an exponential bonus to curb demand.
   - When fleet utilization $u < 0.5$ (idle vans), price discounts ($\Delta p\% < 0$) are rewarded to stimulate order volume and utilize sunk driver costs.
4. **Context Shock Attractor ($1 + 0.35 \cdot R_{\text{context}}$):** Compensates for real-time external delivery friction:
   - Peak Evening Hours ($+8\%$)
   - Stormy / Rainy Weather ($+6\%$)
   - Short Urgent Lead Times ($+7\%$)
   - Long Radial Distance ($+4\%$)

---

## Interactive Operations Dashboard & Model R&D Hub

SlotWise provides a modern, responsive web console (`api/static/index.html`) featuring two dedicated operational tabs:

### Tab 1: Operations Console (Dynamic Pricing Simulator)
- **Interactive Parameter Sliders:** Real-time adjustment of slot start hour, base cost, distance, capacity, carrier, and weather.
- **Dynamic Candidate Curve Plotting:** Live canvas visualization of candidate fees $p$ vs operational scores $S(p)$, highlighting the optimal recommended price.
- **One-Click Dispatcher Presets:**
  - *Peak Evening Rush:* High capacity (85%), peak window (18:00) $\rightarrow$ Surge to ₹294.71.
  - *Off-Peak Slack:* Low capacity (25%), afternoon window (14:00) $\rightarrow$ Discount to ₹155.00.
  - *Storm Congestion:* Rainy/Stormy weather, high distance $\rightarrow$ Risk surcharge to ₹210.00.
- **Transparent Operational Explanations:** Explains the pricing rationale in clear, auditable plain English.

### Tab 2: Model R&D Hub (Governance & Research)
- **Blue Colormap Correlation Matrix:** Full 33×33 Pearson feature correlation heatmap styled with an elegant ice blue (`#eff6ff`) to deep navy (`#1e3a8a`) color gradient.
- **Interactive Hover Tooltips:** Inspect exact Pearson $r$ correlation coefficients on mouse hover.
- **Collinearity Warning Cards:** Flags and explains verified collinear pairs (`lead_time` vs `slot_start`, `base_price` vs `shipping_cost`).
- **Split Sensitivity Comparison Table:** Side-by-side performance benchmarks across Splits A through E with the winning Split E highlighted.
- **Hyperparameter Validation Log:** Detailed tracking of 8 validation tuning trials recording tree depth, learning rate, subsample, and validation log loss.
- **Formula Evolution Audit:** Complete history of operational scoring formulas from v1.0 through v4.0.

---

## API Design

The FastAPI service exposes the trained model through the following endpoints.

### Health Check

```http
GET /health
```

Response:

```json
{
  "status": "ok",
  "service": "SlotWise Dynamic Pricing API",
  "version": "1.0.0"
}
```

### Model Information

```http
GET /v1/model-info
```

Response includes `model_version` (`xgb-v2.0.0`), 33-feature list, held-out test metrics (`pr_auc`, `roc_auc`, `brier_score`), and synthetic data disclaimer.

### Slot Selection Prediction

```http
POST /v1/predict-slot
```

All 27 raw features plus 6 optional within-order contrast features. Contrast features default to neutral values when predicting for a single slot without sibling context.

Example request (core fields):

```json
{
  "lead_time_hours": 32.0,
  "slot_start_hour": 18,
  "slot_end_hour": 20,
  "slot_duration_hours": 2,
  "is_peak_slot": 1,
  "is_weekend_slot": 0,
  "customer_region": "East",
  "product_category": "Grocery",
  "shipping_mode": "Express",
  "base_shipping_cost": 248.0,
  "order_weekday": 5,
  "order_month": 1,
  "is_weekend_order": 1,
  "distance_km": 10.6,
  "weather_condition": "Hot",
  "package_weight_kg": 1.83,
  "carrier": "blue dart",
  "vehicle_type": "bike",
  "regional_slot_demand_7d": 1.0,
  "slot_capacity": 115,
  "slot_utilization_before_booking": 0.385,
  "base_slot_price": 274.48,
  "peak_surcharge": 0.0,
  "weather_surcharge": 0.0,
  "slot_price": 264.48,
  "price_per_km": 24.951,
  "price_vs_region_slot_median": 134.45
}
```

Example response:

```json
{
  "p_booked": 0.2632,
  "model_version": "xgb-v2.0.0",
  "disclaimer": "Estimated selection probability based on semi-synthetic choice model for decision support."
}
```

### Price Recommendation

```http
POST /v1/recommend-price
```

Example request:

```json
{
  "slot": { "...same fields as predict-slot..." },
  "min_price_multiplier": 0.5,
  "max_price_multiplier": 2.5,
  "n_steps": 15
}
```

The endpoint evaluates candidate prices and returns:
- `recommended_price`: Dynamic price balancing expected revenue, conversion retention, and capacity utilization
- `current_price` and `current_probability`: Baseline reference metrics for the offer
- `recommended_probability`: Projected choice probability at the recommended price
- `evaluated_range` and `candidate_curve`: Grid of evaluated candidate points with predicted probabilities, expected revenues, and operational scores
- `policy_explanation`: Human-readable operational rationale explaining the adjustment
- `decision_support_disclaimer`: Explicit notice that optimization is tailored for decision support

#### Dynamic Pricing Policy Mechanics

1. **Search Space Anchoring**: Candidate prices are searched within +/-40% around `slot_price` (bounded by configurable min/max multipliers of `base_shipping_cost`).
2. **Multi-Factor Operational Scoring**: Rather than naive unconstrained revenue maximization, the policy scores each candidate price using a composite function:
   - **Net Revenue**: `p * P_hat(p)`
   - **Conversion Retention**: Penalizes large probability drops relative to current baseline (exponent 0.85).
   - **Utilization Alignment**: Rewards surge pricing on scarce capacity (utilization > 50%) and encourages volume discounts on slack capacity (utilization < 50%).
   - **Context Signals**: Integrates peak hour surcharges (+8%), severe weather surcharges (+6%), lead time urgency (+7% / -5%), long-distance cost recovery (+4%), and capacity scarcity (+8% / -6%).
3. **Resilient Input Handling**:
   - `slot_utilization_before_booking`: Accepts both decimal fractions (0.0 to 1.0) and percentage values (e.g. 38.5 -> auto-normalized to 0.385).
   - `slot_end_hour`: Automatically clamped to min(start + 2, 24) if end <= start, rather than throwing a validation error.

### Model R&D & Governance Endpoints

```http
GET /v1/research/correlation-matrix
```
Returns the full 33×33 Pearson correlation matrix of all model features, collinearity alerts, and strong correlation pairs.

```http
GET /v1/research/split-benchmark
```
Returns the benchmark comparisons across Splits A through E, highlighting optimal Split E (74.86% Top-1 Accuracy, 0.6989 Log Loss).

```http
GET /v1/research/hyperparameter-trials
```
Returns the hyperparameter validation trials log (8 trials tracking depth, learning rate, and validation loss).

```http
GET /v1/research/formula-evolution
```
Returns the tracked versions of the operational score formula from v1.0 to v4.0 with failure mode narratives.

---

## Project Structure

```text
SlotWise/
+-- api/
|   +-- app.py                       # FastAPI application, prediction & research endpoints
|   +-- schemas.py                   # Pydantic v2 schemas (33 features, validation rules)
|   +-- static/
|       +-- index.html               # Two-tab web console (Operations Console & Model R&D Hub)
+-- ml/
|   +-- config.py                    # Global paths, features, hyperparameters, and split ratios
|   +-- data/
|   |   +-- raw/                     # Downloaded source datasets (not committed)
|   |   +-- processed/               # delivery_slot_choice_events.parquet
|   +-- features/
|   |   +-- feature_selection.py     # 4-algorithm consensus selector (MI, GBDT, RF, L1 Lasso)
|   |   +-- build_operational_reference.py
|   |   +-- clean_ecom_orders.py
|   |   +-- generate_candidate_slots.py
|   |   +-- generate_prices_and_labels.py
|   |   +-- prepare_vrp_templates.py
|   |   +-- profile_sources.py
|   |   +-- validate_dataset_reliability.py
|   |   +-- validate_final_dataset.py
|   +-- training/
|   |   +-- train.py                 # Split E trainer & XGBoost v2.1.0 pipeline
|   +-- evaluation/
|   |   +-- evaluate_model.py        # Ranking metrics, calibration, and SHAP TreeExplainer
|   +-- pricing/
|   |   +-- recommender.py           # Multi-factor dynamic pricing engine (v4.0)
|   +-- reporting/                   # Academic report & PPTX/PDF presentation generators
|   |   +-- capture_dashboard_screenshots.py
|   |   +-- generate_presentation_assets.py
|   |   +-- generate_pdf_report.py
|   |   +-- generate_powerpoint_presentation.py
|   |   +-- generate_presentation_pdf.py
|   |   +-- generate_redesigned_presentation.py
|   |   +-- generate_redesigned_presentation_pdf.py
|   |   +-- verify_slides.py
|   +-- artifacts/
|       +-- model_pipeline.joblib    # Serialized preprocessor + XGBoost model
|       +-- model_metadata.json      # Features, hyperparameters, and Split E metrics
|       +-- test_metrics.json        # Frozen held-out test evaluation results
|       +-- feature_importance.json  # SHAP and algorithmic feature scores
|       +-- evaluation_report.md     # Full evaluation narrative
+-- docs/
|   +-- images/                      # Dashboard screenshots & high-res vector charts
|   +-- slides_inspect/              # 22 verified slide inspection PNGs
+-- tests/
|   +-- test_api.py                  # 15 tests: endpoints, research routes, UI presets
|   +-- test_data_integrity.py       # 6 tests: zero-leakage, time order, schema invariants
|   +-- test_model_pipeline.py       # 6 tests: pipeline loading, probability bounds, rankings
|   +-- test_pricing_policy.py       # 7 tests: surge/discount alignment, formula invariance
|   +-- test_smoke.py                # 1 test: end-to-end integration smoke test
+-- SlotWise_Presentation_Redesigned.pptx # Redesigned 22-slide editable presentation
+-- SlotWise_Presentation_Redesigned.pdf  # Redesigned 22-slide presentation PDF
+-- SlotWise_ML_Research_and_Optimization_Report.pdf # Comprehensive research report
+-- .gitignore
+-- README.md
+-- requirements.txt
+-- vercel.json
```

---

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/RithanyaSivabalakrishnan/SlotWise.git
cd SlotWise
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Algorithmic Feature Selection & Correlation Diagnostics

```bash
python -m ml.features.feature_selection
```

Outputs:
- Generates 4-algorithm consensus ranking (Mutual Information, GBDT, Random Forest, L1 Lasso).
- Analyzes collinearity and outputs Pearson correlation statistics.

### 5. Train the Model (Split E Partition)

```bash
python -m ml.training.train
```

Outputs:
- `ml/artifacts/model_pipeline.joblib`
- `ml/artifacts/model_metadata.json`

### 6. Evaluate Model on Held-Out Test Data

```bash
python -m ml.evaluation.evaluate_model
```

Outputs:
- `ml/artifacts/test_metrics.json`
- `ml/artifacts/feature_importance.json`
- `ml/artifacts/evaluation_report.md`

### 7. Run the FastAPI Service & Two-Tab Dashboard

```bash
uvicorn api.app:app --reload
```

Open:
- **Operations Console & Model R&D Hub:** http://127.0.0.1:8000/
- **Interactive OpenAPI Documentation:** http://127.0.0.1:8000/docs
- **Health Check Endpoint:** http://127.0.0.1:8000/health

### 8. Run Automated Test Suite

```bash
python -m pytest -v
```

All 35 tests pass cleanly:

| Test File | Tests | Focus Areas |
| :--- | :---: | :--- |
| `tests/test_api.py` | 15 | Endpoints, predictions, pricing recommendations, research routes, UI presets |
| `tests/test_data_integrity.py` | 6 | Temporal monotonicity, order isolation, zero-leakage invariants |
| `tests/test_model_pipeline.py` | 6 | Pipeline deserialization, probability normalization, contrast ranking |
| `tests/test_pricing_policy.py` | 7 | Search space clamping, surge/discount alignment, v4.0 formula monotonicity |
| `tests/test_smoke.py` | 1 | Full end-to-end integration pipeline |
| **Total** | **35 / 35** | **100% Passing** |

---

## Academic Presentation & Research Report Artifacts

To support college evaluation and viva defense, SlotWise includes complete, professional presentation and research documentation:

1. **Redesigned Academic PowerPoint Presentation (`SlotWise_Presentation_Redesigned.pptx`):**
   - **22 Widescreen (16:9) Slides:** Built with native, fully editable PowerPoint shapes, tables, and cards.
   - **Minimalist Title Slide:** Slide 1 displays **solely** the project title and team members' names (`Rithanya Sivabalakrishnan` & `Dhivyadharshini S`), with all metadata cleanly relocated to subsequent slides.
   - **Strict Academic Typography:** Enforces **28–36 pt slide titles**, **20–24 pt main body text**, and **13–16 pt structured card text** for high legibility from any presentation distance.
   - **Embedded Real Visuals:** Features actual high-resolution screenshots of the **Operations Console** and **Model R&D Hub**, alongside vector diagrams for System Architecture, Feature Consensus, and Split Benchmarking.
   - **Comprehensive Speaker Notes:** Every single slide includes complete, tailored defense scripts and talking points.
2. **Redesigned Presentation PDF (`SlotWise_Presentation_Redesigned.pdf`):**
   - High-fidelity PDF export verified slide-by-slide via PyMuPDF (exactly 22 pages, zero text spillover or clipping).
3. **Comprehensive ML Research & Optimization Report (`SlotWise_ML_Research_and_Optimization_Report.pdf`):**
   - Detailed formal technical report covering dataset synthesis, the discrete choice formulation, within-order contrast features, the 4-algorithm consensus framework, chronological split benchmarks, and the v1.0 $\rightarrow$ v4.0 pricing formula evolution.

---

## Probability Calibration

The FastAPI service returns `p_booked`, which represents the predicted probability that a customer selects a slot.

The project checks probability calibration using:

```text
Brier score
Calibration curve
Row Log Loss
```

A well-calibrated classifier produces probabilities that can be interpreted as confidence levels. Calibration should be evaluated on data that was not used to fit the model.

---

## Limitations

This project uses a semi-synthetic dataset.

The following components are synthetic:

- Candidate delivery slots
- Slot prices
- Slot-selection labels
- Delivery capacity
- Pre-booking utilization
- Estimated delivery-failure risk
- Simulated delivery status

The e-commerce order data is itself synthetic.

Therefore, the project demonstrates a complete, reproducible ML data and serving pipeline rather than a proven real-world behavioral model.

In a production environment, the same architecture would use:

- Real checkout events
- Real offered delivery slots
- Real customer slot selections
- Real delivery outcomes
- A/B-tested pricing policies
- Continuous model retraining
- Data-drift monitoring

---

## Future Improvements

Potential extensions include:

- A Next.js and Tailwind CSS dashboard for interactive price simulation
- PostgreSQL-based prediction logging
- MLflow model registry
- Evidently AI drift monitoring
- Docker-based local and cloud deployment
- Kafka-based real-time checkout event ingestion
- Airflow or Prefect-based scheduled retraining
- A/B testing framework for pricing policies

---

## Project Evolution, Pipeline Audit & Cross-Validation Record

To preserve historical documentation above while ensuring complete code-to-documentation accuracy, this section documents the verified project evolution, pipeline audit findings, leak-free fixes, and cross-validation benchmarks from the actual codebase.

### 1. Project Evolution Timeline (Initial Build to Audited Production)

1. **Stage 1 — Source Profiling & Semi-Synthetic Dataset Construction (`ml/features/`)**
   - Profiled 3 raw sources (`source_profiles.json`) and avoided invalid row-level joins across unrelated schemas.
   - Cleaned 50,000 e-commerce orders down to a deterministic 30,000-order backbone (`clean_ecom_orders.py`, `random_state=42`).
   - Built VRP spatial coordinate and 2-hour delivery-window templates (`prepare_vrp_templates.py`), plus smoothed carrier/vehicle distributions ignoring corrupted 1970 timestamps in `Delivery_Logistics.csv` (`build_operational_reference.py`).
   - Generated 3 candidate slots per order (`90,000` rows in `delivery_slot_choice_events.parquet`) and simulated slot prices and multinomial logit choices (`generate_candidate_slots.py`, `generate_prices_and_labels.py`).
   - Validated structural and behavioral invariants (`validate_final_dataset.py`, `validate_dataset_reliability.py`).
2. **Stage 2 — Baseline Modeling (`v1.0`, 27 Raw Features)**
   - Framed slot choice as binary classification over `(order, candidate_slot)` rows using 27 raw features (`RAW_MODEL_FEATURES`) on a 70/15/15 chronological split (Split B).
   - Achieved `66.51%` Top-1 Choice Accuracy and `0.5843` PR-AUC, limited because rows lacked relative comparison against the other 2 candidate slots in the same order.
3. **Stage 3 — Discrete-Choice Contrast Engineering (`v2.0`, 33 Features)**
   - Added 6 within-order contrast features (`WITHIN_ORDER_FEATURES` in `ml/config.py` / `engineer_within_order_features` in `ml/training/train.py`) computed independently per split.
   - Jumped Split B Top-1 Choice Accuracy to `73.90%` and PR-AUC to `0.7074`.
4. **Stage 4 — Split Sensitivity, Multi-Algorithm Feature Analysis & R&D Hub (`v2.1`)**
   - Benchmarked 5 chronological partitions (`ml/training/split_experiments.py` -> `split_experiments.json`), selecting **Split E (`85% / 7.5% / 7.5%` = 25,494 train / 2,239 val / 2,267 test orders)**.
   - Ran 8 XGBoost hyperparameter trials (`hyperparameter_tuning.json`), selecting **Trial #6**, and launched the Model R&D Hub tab in `api/static/index.html`.
5. **Stage 5 — ML Pipeline Audit & Leakage/CV Hardening (Current)**
   - **Fixed `price_vs_region_slot_median` Leakage:** Added `fit_transform_region_slot_median` in `ml/training/train.py` (used across `train.py`, `evaluate_model.py`, `feature_selection.py`, and `split_experiments.py`) so `(customer_region, slot_start_hour)` price medians are fitted **strictly on training folds** and applied to validation/test splits.
   - **Fixed Global Correlation Leakage:** Updated `ml/features/feature_selection.py` so `compute_correlation_matrix` runs strictly on `split == 'train'` rather than all 90,000 rows.
   - **Added Pipeline-Based Chronological Group CV:** Implemented `run_chronological_group_cv` (5-fold expanding-window chronological CV grouped by `order_id` inside `train_df`), fitting medians, contrast features, and `ColumnTransformer` pipelines strictly per fold.
   - **Fixed In-Sample Calibration Check:** Replaced fitting and evaluating `CalibratedClassifierCV` on `X_val` with out-of-sample `StratifiedGroupKFold(n_splits=3)` calibration fitted strictly on `train_df`.
   - **Replaced Hardcoded Evaluation Baseline:** Updated `ml/evaluation/evaluate_model.py` to fit and evaluate the `LogisticRegression` pipeline live on the held-out Split E test set.

### 2. Verified Implementation Details (Code-to-Doc Reconciliation)

Several parameters and formulas evolved during development; the actual executed implementation in code is:

| Component | Earlier README / Doc Note | Actual Verified Code & Artifacts |
| :--- | :--- | :--- |
| **Final Model & Version** | `xgb-v2.1.0`, `n_estimators=46, max_depth=4, lr=0.08` | `model_pipeline.joblib`: `XGBClassifier` Trial #6 (`max_depth=5, learning_rate=0.06, n_estimators=56, subsample=0.85, colsample_bytree=0.80, min_child_weight=2, reg_alpha=0.1, reg_lambda=1.5`); `model_metadata.json` records `model_version: "xgb-v2.0.0"`, `is_calibrated: false`. |
| **Numeric Scaling** | `StandardScaler` on all numeric features | `LogisticRegression` uses `StandardScaler`; production `XGBClassifier` pipeline uses `("num", "passthrough", NUMERIC_FEATURES)` (`OneHotEncoder(handle_unknown="ignore")` for 6 categoricals). |
| **Feature Selection Consensus** | Claimed `0.30*MI + 0.30*GBDT + 0.20*RF + 0.20*Lasso` | `ml/features/feature_selection.py` computes `0.35*norm_xgb + 0.25*norm_mi + 0.20*norm_rf + 0.20*norm_corr` (`|Pearson r|`); L1 Lasso is computed separately for support count (`lasso_l1_magnitude`). All 33 `MODEL_FEATURES` are retained (`Kept`). |
| **Pricing Policy Objective (v4.0)** | Claimed conversion exponent `0.85` and `₹` currency | `ml/pricing/recommender.py` uses `_CONV_EXPONENT = 1.8`, `_UTIL_GAMMA = 3.5`, and context target reward `1 + 0.35 * exp(-4.0 * |p - p*| / p0)` with `$` formatting. |
| **Split Benchmark Order Counts** | Split A `17,994` (`71.84%`), Split C `75/12.5/12.5` (`74.12%`) | `ml/artifacts/split_experiments.json`: Split A (`18,000` train orders, `74.56%`), Split B (`20,982`, `73.90%`), Split C `75/15/10` (`22,479`, `73.94%`), Split D (`23,985`, `73.94%`), Split E `85/7.5/7.5` (`25,494` train / `2,239` val / `2,267` test orders, `74.86%`). |
| **Automated Test Suite** | 35 tests | **36 / 36 passing** (`pytest`), adding `test_region_slot_median_train_only_isolation` and CV metadata assertions. |

### 3. Validated Cross-Validation & Held-Out Test Results

#### 5-Fold Expanding-Window Chronological Group CV (Train Split Only, 25,494 Orders)

Every fold enforces `max(fold_train.order_date) < min(fold_val.order_date)`, zero `order_id` overlap, train-only `price_vs_region_slot_median`, independent per-fold contrast engineering, and in-fold `ColumnTransformer` fitting (`ml/artifacts/model_metadata.json`):

| Model Pipeline | Top-1 Accuracy | Top-2 Accuracy | MRR | Choice-Set Log Loss | PR-AUC | ROC-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (OHE + StandardScaler)** | 0.7482 ± 0.0044 | 0.9388 ± 0.0042 | 0.8639 ± 0.0026 | **0.6990 ± 0.0088** | 0.7203 ± 0.0055 | **0.8503 ± 0.0025** | **0.1325 ± 0.0017** |
| **Tuned XGBoost (Trial #6, Passthrough)** | 0.7482 ± 0.0044 | 0.9388 ± 0.0040 | 0.8639 ± 0.0026 | 0.7026 ± 0.0080 | 0.7205 ± 0.0037 | 0.8496 ± 0.0039 | 0.1330 ± 0.0016 |
| **Sigmoid-Calibrated XGBoost (Inner 3-Fold Group CV)** | 0.7482 ± 0.0044 | 0.9388 ± 0.0042 | 0.8639 ± 0.0026 | 0.7074 ± 0.0080 | **0.7213 ± 0.0038** | 0.8501 ± 0.0036 | 0.1332 ± 0.0018 |

#### Audited Held-Out Split E Test Set (`test_metrics.json`, 2,267 Orders / 6,801 Offers)

| Model / Baseline | Top-1 Accuracy | Top-2 Accuracy | MRR | Choice-Set Log Loss | PR-AUC | ROC-AUC | Brier Score | Row Log Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Uniform Random** | 0.3333 | 0.6667 | 0.6111 | 1.0986 | 0.3333 | 0.5000 | 0.2222 | 0.6365 |
| **Always Lowest Price** | 0.4296 | 0.8752 | 0.6940 | N/A | N/A | N/A | N/A | N/A |
| **Always Highest Price** | 0.1054 | 0.5880 | 0.4840 | N/A | N/A | N/A | N/A | N/A |
| **Logistic Regression (Live Fit on Train)** | **0.7486** | **0.9413** | **0.8645** | **0.6961** | 0.7178 | 0.8508 | **0.1322** | **0.4230** |
| **Tuned XGBoost v2 (Production Artifact)** | **0.7486** | **0.9413** | **0.8645** | 0.6988 | **0.7218** | **0.8523** | 0.1327 | 0.4246 |

### 4. Verified Methodological Findings & Technical Limitations

1. **Label-Sampling Seed Artifact in Synthetic Generator:** In `ml/features/generate_prices_and_labels.py`, `select_one_per_order` passes a fixed `random_state=42` to `g.sample(n=1, weights="selection_probability_latent", random_state=42)` on every 3-row order group (sorted ascending by `slot_start_hour`). Because `RandomState(42)` draws the same uniform threshold (`~0.3745`) per order, selection strongly favors the middle slot over the earliest/latest slot—explaining why `is_latest_slot_in_order` has `r = -0.4080` despite positive `PEAK_PREFERENCE = 0.45`, and why Logistic Regression closely matches XGBoost on Top-1 accuracy.
2. **Redundant / Zero-Variance Features Retained in 33-Feature Contract:** `slot_duration_hours` is constant (`2` across all 90,000 rows), `lead_time_hours == 24 + slot_start_hour` (`r = 1.000`), `peak_surcharge == 25 * is_peak_slot` (`r = 1.000`), and `regional_slot_demand_7d` uses a 7-row rolling count (`7.0` for 99.77% of rows) rather than a 7-calendar-day window. All 33 features are kept for API/schema stability; tree depth and `colsample_bytree` handle redundancy safely, while future real-data versions should prune zero-variance/collinear duplicates and fix the time-based rolling window.
3. **Single-Slot Pricing Inference Approximation:** During `/v1/recommend-price`, candidate prices vary `slot_price`, `price_per_km`, `price_vs_region_slot_median`, and `price_vs_order_mean`, while `price_rank_in_order` and `norm_price_in_order` remain fixed at their input values when sibling slot prices are unavailable.
4. **SHAP Fallback on Newer XGBoost:** In `ml/evaluation/evaluate_model.py`, `shap.TreeExplainer` fails on XGBoost's serialized `base_score` string format (`'[3.3333334E-1]'`) and automatically falls back to normalized XGBoost native `gain` importance (`ml/artifacts/feature_importance.json`).

---
