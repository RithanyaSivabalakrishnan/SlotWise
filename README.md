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
| Language          | Python 3.11+          |
| Data processing   | pandas, NumPy         |
| Data validation   | Pandera               |
| Machine learning  | scikit-learn, XGBoost |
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

| Model               | Purpose                        |
| ------------------- | ------------------------------ |
| DummyClassifier     | Sanity-check baseline          |
| Logistic Regression | Interpretable baseline         |
| Random Forest       | Non-linear tree-based baseline |
| XGBoost             | Final model                    |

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
  "status": "ok"
}
```

### Model Information

```http
GET /v1/model-info
```

### Slot Selection Prediction

```http
POST /v1/predict-slot
```

Example request:

```json
{
  "lead_time_hours": 24.0,
  "slot_start_hour": 18,
  "is_peak_slot": true,
  "slot_price": 129.0,
  "order_value": 250.0,
  "shipping_cost": 45.0,
  "distance_km": 8.4,
  "postal_code": "60329"
}
```

Example response:

```json
{
  "p_booked": 0.62,
  "model_version": "xgb-v1.0.0"
}
```

### Price Recommendation

```http
POST /v1/recommend-price
```

The endpoint returns:

- Predicted booking probability at the current price
- Recommended slot price
- Model version

Interactive API documentation is available at:

```text
/docs
```

---

## Project Structure

```text
slot-pricing-ml/
├── api/
│   ├── app.py
│   ├── schemas.py
│   ├── services/
│   └── tests/
├── ml/
│   ├── config.py
│   ├── data/
│   │   ├── raw/
│   │   └── processed/
│   ├── features/
│   ├── training/
│   ├── evaluation/
│   └── artifacts/
├── notebooks/
├── tests/
├── .github/workflows/
├── .gitignore
├── README.md
├── requirements.txt
└── vercel.json
```

---

## How to Run Locally

### 1. Clone the repository

```bash
git clone [https://github.com/your-username/slot-pricing-ml.git](https://github.com/your-username/slot-pricing-ml.git)
cd slot-pricing-ml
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

### 4. Download source datasets

Place the downloaded files in:

```text
ml/data/raw/
```

Required files:

```text
E-Commerce Order Fulfillment Dataset (50K Records).csv
Delivery_Logistics.csv
XY.xlsx
TW.xlsx
```

### 5. Run the data preparation pipeline

```bash
python -m ml.features.profile_sources
python -m ml.features.clean_ecom_orders
python -m ml.features.prepare_vrp_templates
python -m ml.features.build_operational_reference
python -m ml.features.generate_candidate_slots
python -m ml.features.generate_prices_and_labels
python -m ml.features.validate_final_dataset
python -m ml.features.validate_dataset_reliability
```

### 6. Train the model

```bash
python -m ml.training.train
```

### 7. Evaluate the model

```bash
python -m ml.evaluation.evaluate_model
```

This evaluates the trained model on the held-out test set and saves:

```text
ml/artifacts/test_metrics.json
```

### 8. Run the FastAPI service

```bash
uvicorn api.app:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

### 9. Run tests

```bash
pytest
```

---

## Deployment

The FastAPI service is deployed to Vercel.

Vercel supports FastAPI applications through its Python runtime and deploys them as serverless functions.

### Deployment steps

1. Push the repository to GitHub.
2. Import the repository into Vercel.
3. Ensure `requirements.txt` is present.
4. Ensure `api/app.py` exposes a FastAPI `app` instance.
5. Deploy the project.
6. Test the public URL.

Example:

```text
[https://your-project.vercel.app/docs](https://your-project.vercel.app/docs)
[https://your-project.vercel.app/health](https://your-project.vercel.app/health)
```

---

## Model Evaluation

Model evaluation is performed only on the held-out test set after the model and preprocessing pipeline are frozen.

The evaluation script calculates:

```text
ROC-AUC
PR-AUC
Brier score
Precision
Recall
F1-score
Classification report
```

The primary metric is PR-AUC because it measures how well the model identifies selected slots among candidate slots.

The Brier score and calibration curve are used to assess whether predicted probabilities such as `p_booked = 0.80` are meaningful.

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