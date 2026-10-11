# Dynamic Delivery Slot Pricing Using Classical Machine Learning

An end-to-end machine learning project that predicts the probability of a customer selecting a delivery time slot and recommends a dynamic price for that slot.

The system is designed for an e-commerce last-mile logistics business where fixed-price delivery slots lead to overbooked peak slots, failed deliveries, reattempt costs, and underutilized off-peak capacity.

---

## Business Problem

E-commerce logistics companies often offer delivery time slots at fixed prices.

This creates two operational problems:

- High-demand slots become congested, increasing failed deliveries and reattempt costs.
- Low-demand slots remain underutilized, reducing driver and vehicle efficiency.

The objective is to build a classical machine learning model that estimates:

```text
P(customer selects a delivery slot | order, slot, price, operational context)
```

The predicted probability can then be used to recommend a dynamic slot price:

- Increase price for high-demand or high-congestion slots.
- Reduce price for low-demand or off-peak slots.
- Reduce failed deliveries and improve capacity utilization.

---

## Project Scope

This project focuses on classical machine learning using tabular and time-based data.

It does **not** use deep learning, neural networks, computer vision, or large language models.

The final system includes:

- A reproducible data preparation pipeline
- A semi-synthetic candidate-slot choice dataset
- Time-based train/validation/test splitting
- XGBoost-based slot-selection prediction
- SHAP-based model explainability
- Model evaluation and probability-calibration checks
- A FastAPI inference service
- Automated tests and CI
- Deployment to Vercel

---

## Tech Stack

| Layer             | Technology            |
| ----------------- | --------------------- |
| Language          | Python 3.11+ (Tested through 3.14) |
| Data processing   | pandas, NumPy                      |
| Data validation   | Pydantic v2, Custom Test Suites    |
| Machine learning  | scikit-learn, XGBoost              |
| Explainability    | SHAP                  |
| Model persistence | joblib                |
| API               | FastAPI, Pydantic v2  |
| Local server      | Uvicorn               |
| Testing           | pytest, httpx         |
| CI/CD             | GitHub Actions        |
| Deployment        | Vercel                |
| Version control   | Git, GitHub           |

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

| Source                                                                                                       | Role in Project                                                                         |
| ------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------- |
| [Kaggle E-Com Shipping Dataset](https://www.kaggle.com/datasets/yashch05/e-com-shipping-dataset)             | Temporal order backbone: 50,000 synthetic e-commerce orders from 2022 to 2025           |
| [Zenodo E-commerce VRP with Time Windows](https://zenodo.org/records/18279070)                               | Spatial coordinate template and feasible 2-hour or 4-hour delivery-window template      |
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

| Value | Meaning                         |
| ----- | ------------------------------- |
| 1     | Candidate slot was selected     |
| 0     | Candidate slot was not selected |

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

| Feature              | Description                               | Why It Is Used                                                       |
| -------------------- | ----------------------------------------- | -------------------------------------------------------------------- |
| `order_id`           | Unique order identifier                   | Groups all candidate slots belonging to one order                    |
| `order_date`         | Date and time of order placement          | Enables time-based splitting and lead-time calculation               |
| `customer_region`    | Geographic region of the customer         | Demand, delivery feasibility, and pricing sensitivity vary by region |
| `product_category`   | Product category ordered                  | Product type affects urgency and delivery expectations               |
| `shipping_mode`      | Standard, Express, or Same Day            | Service level affects customer expectations and price                |
| `base_shipping_cost` | Historical shipping cost for the order    | Provides a realistic anchor for generated slot prices                |
| `order_weekday`      | Day of week of order placement            | Captures weekday demand patterns                                     |
| `order_month`        | Month of order placement                  | Captures seasonality                                                 |
| `is_weekend_order`   | Whether the order was placed on a weekend | Weekend behavior can differ from weekday behavior                    |

### Slot Context Features

| Feature               | Description                                  | Why It Is Used                                                         |
| --------------------- | -------------------------------------------- | ---------------------------------------------------------------------- |
| `slot_date`           | Date of the proposed delivery slot           | Required for lead-time calculation                                     |
| `slot_start_hour`     | Start hour of the delivery window            | Defines the offered slot                                               |
| `slot_end_hour`       | End hour of the delivery window              | Defines the offered slot                                               |
| `slot_duration_hours` | Length of the delivery window                | Longer windows may be more convenient but less operationally efficient |
| `is_peak_slot`        | Whether the slot falls in a peak period      | Core feature for dynamic pricing                                       |
| `is_weekend_slot`     | Whether delivery occurs on a weekend         | Weekend availability affects customer choice                           |
| `lead_time_hours`     | Hours between order placement and slot start | Customers may prefer or avoid short or long lead times                 |

### Spatial Features

| Feature                    | Description                         | Why It Is Used                                       |
| -------------------------- | ----------------------------------- | ---------------------------------------------------- |
| `customer_x`, `customer_y` | Planar customer location template   | Provides realistic spatial dispersion                |
| `depot_x`, `depot_y`       | Fulfillment-location proxy          | Needed to calculate distance                         |
| `distance_km`              | Distance between depot and customer | Affects delivery cost, feasibility, and failure risk |

### Operational Features

| Feature                  | Description                               | Why It Is Used                                                      |
| ------------------------ | ----------------------------------------- | ------------------------------------------------------------------- |
| `weather_condition`      | Weather condition during delivery         | Weather affects reliability and operational cost                    |
| `package_weight_kg`      | Package weight                            | Heavier packages may affect delivery feasibility                    |
| `carrier`                | Delivery carrier scenario                 | Different carriers have different reliability profiles              |
| `vehicle_type`           | Delivery vehicle scenario                 | Vehicle suitability depends on distance and package characteristics |
| `estimated_failure_risk` | Estimated probability of delivery failure | Used for business-impact simulation after slot selection            |

### Demand and Capacity Features

| Feature                           | Description                                      | Why It Is Used                                       |
| --------------------------------- | ------------------------------------------------ | ---------------------------------------------------- |
| `regional_slot_demand_7d`         | Recent demand for a region and slot combination  | Captures demand pressure using only past information |
| `slot_capacity`                   | Available delivery capacity                      | Needed for utilization and pricing simulation        |
| `slot_utilization_before_booking` | Capacity utilization before the booking decision | Represents scarcity without using future information |

### Price Features

| Feature                       | Description                                 | Why It Is Used                                           |
| ----------------------------- | ------------------------------------------- | -------------------------------------------------------- |
| `base_slot_price`             | Base price before surcharges and discounts  | Anchors pricing to historical shipping cost and distance |
| `peak_surcharge`              | Additional charge for peak slots            | Represents higher demand and congestion                  |
| `weather_surcharge`           | Additional charge for adverse weather       | Represents higher operational risk                       |
| `slot_price`                  | Final price presented to the customer       | Central decision variable                                |
| `price_per_km`                | Price normalized by distance                | Captures price relative to delivery distance             |
| `price_vs_region_slot_median` | Price relative to comparable regional slots | Captures whether a slot is relatively expensive          |

---

## Leakage Prevention

The following fields are excluded from model features because they are not known at the time of slot selection:

```text
Delivery_Date
Delivery_Days
Delivery_Status
Customer_Rating
actual_delivery_time_hours
future demand aggregates
post-booking utilization
selection_probability_latent
selected_slot_rank
simulated_delivery_status
estimated_failure_risk
```

The model uses only information that would be available before the customer chooses a slot.

---

## Train, Validation, and Test Split

The dataset is split by time, not randomly.

```text
Train:      earliest 70% of orders
Validation: next 15% of orders
Test:       latest 15% of orders
```

This prevents temporal leakage.

The test set is used only once for final evaluation.

---

## Machine Learning Approach

### Models

| Model                           | Purpose                                             |
| ------------------------------- | --------------------------------------------------- |
| DummyClassifier (Stratified)    | Sanity-check baseline                               |
| Logistic Regression             | Interpretable linear baseline                       |
| Tuned XGBoost (Early Stopped)   | Final gradient-boosted tree model with early stop   |

### Model Features

```python
FEATURES = [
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

TARGET = "slot_selected"
```

### Evaluation Metrics

The project uses metrics appropriate for a binary classification problem with probability outputs:

```text
PR-AUC
ROC-AUC
Precision
Recall
F1-score
Brier score
Calibration curve
```

PR-AUC is the primary ranking metric because the target represents a slot-selection event in a three-candidate choice setup.

For this dataset, the random baseline PR-AUC is approximately:

```text
0.3333
```

because each order has three candidates and exactly one is selected.

A model with PR-AUC clearly above `0.3333` is learning useful patterns.

### Probability Calibration

The FastAPI service returns `p_booked`, which represents the predicted probability that a customer selects a slot.

Therefore, the project checks probability calibration using:

```text
Brier score
Calibration curve
```

A well-calibrated classifier produces probabilities that can be interpreted as confidence levels. Calibration should be evaluated on data that was not used to fit the model.

### Test Split Performance Results

Evaluated on the held-out test split (13,518 candidate slots across 4,506 orders):

| Metric Category | Metric | Test Model Value | Random Baseline | Interpretation |
| :--- | :--- | :---: | :---: | :--- |
| **Choice Ranking** | **Top-1 Choice Accuracy** | **66.51%** | 33.33% | Preferred candidate chosen in 66.5% of orders (2.0× baseline) |
| | **Top-2 Choice Accuracy** | **90.92%** | 66.67% | Selected slot ranked in top 2 in >90% of checkout sessions |
| | **Mean Reciprocal Rank (MRR)** | **0.8174** | 0.6111 | High ranking efficiency across 3 candidate offers |
| | **Choice-Set Log Loss** | **0.8691** | 1.0986 | Substantial entropy reduction over uniform choice |
| **Row Classification** | **PR-AUC (Primary)** | **0.5843** | 0.3333 | +25.10% precision-recall lift over prior |
| | **ROC-AUC** | **0.7581** | 0.5000 | Strong global discriminatory separability |
| | **Brier Score** | **0.1811** | 0.2222 | Low mean squared error of predicted probabilities |
| | **Row Log Loss** | **0.5368** | 0.6365 | Well-calibrated probabilistic output |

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

Response includes `model_version`, feature count, feature list, held-out test metrics (`pr_auc`, `roc_auc`, `brier_score`), and synthetic data disclaimer.

### Slot Selection Prediction

```http
POST /v1/predict-slot
```

Example request:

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
  "model_version": "xgb-v1.1.0",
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
  "slot": {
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
  },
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
1. **Search Space Anchoring**: Candidate prices are searched within ±40% around `slot_price` (bounded by configurable min/max multipliers of `base_shipping_cost`).
2. **Multi-Factor Operational Scoring**: Rather than naive unconstrained revenue maximization ($p \times \text{prob}$), the policy scores each candidate price using:
   $$\text{Score} = (\text{Net Revenue}) \times (\text{Conversion Retention})^{0.85} \times \text{Utilization Alignment} \times (1 + 0.35 \times \text{Context Reward})$$
   - **Conversion Retention**: Penalizes large probability drops relative to current baseline.
   - **Utilization Alignment**: Rewards surge pricing on scarce capacity ($\text{utilization} > 50\%$) and encourages volume discounts on slack capacity ($\text{utilization} < 50\%$).
   - **Context Signals**: Integrates peak hour surcharges (+8%), severe weather surcharges (+6%), lead time urgency (+7% / −5%), long-distance cost recovery (+4%), and capacity scarcity (+8% / −6%).
3. **Resilient Input Handling**:
   - `slot_utilization_before_booking`: Accepts both decimal fractions ($0.0 \le u \le 1.0$) and percentage values ($1.0 < u \le 100.0$, automatically normalized by dividing by 100).
   - `slot_end_hour`: If accidentally submitted with $\text{end} \le \text{start}$, it is automatically clamped to $\min(\text{start} + 2, 24)$ rather than throwing a validation error.

### Operations Dashboard

```http
GET /
```

Interactive, responsive web console for operators to test scenarios, review elasticity curves, and simulate dynamic pricing recommendations in real time. Interactive API documentation is also available at `/docs`.

---

## Project Structure

```text
SlotWise/
├── api/
│   ├── app.py
│   ├── schemas.py
│   └── static/
│       └── index.html
├── ml/
│   ├── config.py
│   ├── data/
│   │   ├── raw/
│   │   └── processed/
│   ├── features/
│   │   ├── build_operational_reference.py
│   │   ├── clean_ecom_orders.py
│   │   ├── generate_candidate_slots.py
│   │   ├── generate_prices_and_labels.py
│   │   ├── prepare_vrp_templates.py
│   │   ├── profile_sources.py
│   │   ├── validate_dataset_reliability.py
│   │   └── validate_final_dataset.py
│   ├── training/
│   │   └── train.py
│   ├── evaluation/
│   │   └── evaluate_model.py
│   ├── pricing/
│   │   └── recommender.py
│   └── artifacts/
│       ├── model_pipeline.joblib
│       ├── model_metadata.json
│       ├── test_metrics.json
│       ├── feature_importance.json
│       └── evaluation_report.md
├── tests/
│   ├── test_data_integrity.py
│   ├── test_model_pipeline.py
│   ├── test_pricing_policy.py
│   ├── test_api.py
│   └── test_smoke.py
├── .gitignore
├── README.md
├── requirements.txt
└── vercel.json
```

---

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/your-username/SlotWise.git
cd SlotWise
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Data preparation pipeline (Already Complete)

To re-run or audit the existing preprocessing pipeline:

```bash
python -m ml.features.validate_final_dataset
python -m ml.features.validate_dataset_reliability
```

### 5. Train the model

Trains Dummy baseline, Logistic Regression baseline, and XGBoost, evaluates on the chronological validation split, and exports the inference pipeline:

```bash
python -m ml.training.train
```

Outputs:
- `ml/artifacts/model_pipeline.joblib`
- `ml/artifacts/model_metadata.json`

### 6. Evaluate the model on held-out test data

Evaluates the frozen model on the held-out test split only and computes ranking metrics, calibration deciles, and SHAP TreeExplainer feature importance:

```bash
python -m ml.evaluation.evaluate_model
```

Outputs:
- `ml/artifacts/test_metrics.json`
- `ml/artifacts/feature_importance.json`
- `ml/artifacts/evaluation_report.md`

### 7. Run the FastAPI service and Operations Dashboard

```bash
uvicorn api.app:app --reload
```

Open:
- Dashboard: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- Interactive API Docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Health Check: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

### 8. Run automated tests

```bash
python -m pytest -v
```

---

## Model Evaluation Results

Model evaluation is performed exclusively on the held-out test split (13,518 candidate slot offers across 4,506 unique orders) representing chronologically future orders with zero test-set tuning.

### Verified Test Split Metrics

| Metric Category | Metric | Test Split Value | Baseline (Random) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Choice Ranking** | **Top-1 Choice Accuracy** | **0.6651** | 0.3333 | Top-scored slot chosen in **66.5%** of 3-slot choice sets |
| **Choice Ranking** | **Top-2 Choice Accuracy** | **0.9092** | 0.6667 | Chosen slot in top 2 in **90.9%** of choice sets |
| **Choice Ranking** | **Mean Reciprocal Rank (MRR)** | **0.8174** | 0.6111 | Evaluates ranking position of the selected slot |
| **Choice Calibration** | **Choice-Set Log Loss** | **0.8691** | 1.0986 | Log loss using within-order normalized choice probabilities |
| **Row Classification** | **PR-AUC (Primary)** | **0.5843** | 0.3333 | Substantial lift of **+0.2510** over class prior baseline |
| **Row Classification** | **ROC-AUC** | **0.7581** | 0.5000 | Strong discriminative ability between selected & non-selected slots |
| **Row Calibration** | **Brier Score** | **0.1811** | 0.2222 | Low quadratic penalty; probabilities are well-calibrated |
| **Row Classification** | **Log Loss** | **0.5368** | 0.6365 | Logarithmic penalty confirms well-behaved probability bounds |

### Baseline Comparison on Test Set

| Approach / Policy | Top-1 Accuracy | Top-2 Accuracy | MRR | Choice Log Loss | Row PR-AUC | Row Brier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Uniform Random Choice** | 0.3333 | 0.6667 | 0.6111 | 1.0986 | 0.3333 | 0.2222 |
| **Always Lowest Price Rule** | 0.4368 | 0.7712 | 0.6976 | N/A | N/A | N/A |
| **Always Highest Price Rule** | 0.1101 | 0.4281 | 0.4874 | N/A | N/A | N/A |
| **Logistic Regression Baseline** | 0.6305 | 0.8074 | 0.7832 | 0.9531 | 0.5559 | 0.1906 |
| **Tuned Frozen XGBoost (Selected)** | **0.6651** | **0.9092** | **0.8174** | **0.8691** | **0.5843** | **0.1811** |

### Lead-Time Investigation & Leakage Audit

1. **Non-Leakage Verification:** `lead_time_hours` represents the duration between order placement and delivery window start ($t_{slot} - t_{order}$). Because this interval is displayed to customers at checkout, it is **known before slot selection** and is not post-choice leakage.
2. **Deterministic Collinearity:** Because the synthetic orders normalize order times to midnight and slots to next-day delivery, $\text{lead\_time\_hours} = 24 + \text{slot\_start\_hour}$ identically for 100% of rows ($r = 1.000$).
3. **Feature Ablation:** Removing `lead_time_hours` during validation ablation yielded Top-1 accuracy of 0.6538 (vs 0.6545 baseline) and PR-AUC of 0.5727 (vs 0.5728 baseline). The model achieves near-identical ranking because `slot_start_hour` preserves the exact same temporal ordering.

### Subgroup Stability Highlights

- **Temporal Period:** Early Test (May-Sep 2025: Top-1 = 0.6622, PR-AUC = 0.5824) vs. Late Test (Sep-Dec 2025: Top-1 = 0.6679, PR-AUC = 0.5861) indicates stable temporal performance.
- **Regions:** Consistent Top-1 choice accuracy across all 5 regions (East: 0.6611, Central: 0.6725, North: 0.6633, South: 0.6622, West: 0.6663).
- **Price Terciles:** Higher selection rate on low-price tercile (39.8%) vs high-price tercile (26.9%), matching expected price elasticity.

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