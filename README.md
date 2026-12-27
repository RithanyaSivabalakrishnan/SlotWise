# SlotWise: Delivery Slot Pricing

[![Tests](https://github.com/RithanyaSivabalakrishnan/SlotWise/actions/workflows/tests.yml/badge.svg)](https://github.com/RithanyaSivabalakrishnan/SlotWise/actions/workflows/tests.yml)

**[Try the live demo](https://slot-wise-coral.vercel.app/)** · [API documentation](https://slot-wise-coral.vercel.app/docs)

SlotWise predicts which delivery slot a customer will choose, then suggests prices that steer demand away from busy slots. It covers the full path from data generation to a tested API and dashboard.

Built by **Rithanya Sivabalakrishnan** and **Dhivyadharshini S** for a Semester 5 Machine Learning Lab.

> **The customers are simulated.** No real shopper is in the data. Results show how well the models recover simulated preferences, not real demand or revenue.

## The problem

If every delivery slot costs the same, evening slots fill up while morning vans leave half empty. Pricing can spread that demand, which takes two steps:

1. **Predict:** how likely is each of the three offered slots to be chosen at these prices?
2. **Decide:** which prices give the best balance of revenue and van space?

## Results

Test period: 2,267 orders from 16 September to 31 December 2025.

| Model | Top-1 accuracy | Choice log loss (lower is better) |
| --- | --- | --- |
| Guessing | 33.3% | 1.0986 |
| Always the cheapest slot | 39.7% | – |
| **Conditional logit (used)** | **42.4%** | **1.0727** |
| Logistic regression | 42.0% | 1.0725 |
| XGBoost, tuned with Optuna | 41.2% | 1.0732 |
| Best possible on this data | 41.6% | 1.0734 |

- The margin on Top-1 is about ±2 points, so the three trained models are too close to separate. The simplest one is used.
- "Best possible" uses the simulator's own formula. Customers also have random taste, so nothing can reliably beat it. Landing slightly above it is luck.

**Pricing policies in simulation.** Every policy keeps the same average price per order.

| Policy | Revenue per order | Evening bookings | Bookings in nearly full slots |
| --- | --- | --- | --- |
| Flat price | $174.06 | 46.8% | 5.2% |
| Fixed rules (peak +$25, off-peak −$10) | $173.86 | 37.4% | 5.1% |
| **SlotWise** | **$174.55** | 42.2% | 4.7% |

SlotWise earns about 0.3% more than flat pricing with quieter evenings. The fixed rules spread demand more, but earn slightly less.

## How it works

```mermaid
flowchart LR
  A[Order data] --> B[Offer 3 slots per order]
  B --> C[Set prices and simulate choices]
  C --> D[Split by date]
  D --> E[Tune and compare models]
  E --> F[Saved model]
  F --> G[FastAPI]
  G --> H[Dashboard]
```

### Data

No public dataset has offered slots, prices and choices together, so SlotWise builds one: 30,000 orders with three slots each, or 90,000 rows.

| Source | Used for |
| --- | --- |
| [E-Com Shipping, Kaggle](https://www.kaggle.com/datasets/yashch05/e-com-shipping-dataset) (itself synthetic) | Order dates, regions, categories and shipping costs |
| [VRP with Time Windows, Zenodo](https://zenodo.org/records/18279070) | Map points for distances |
| [Delivery Logistics, Kaggle](https://www.kaggle.com/datasets/ayeshaseherr/delivery-logistics-dataset) | How common each carrier and vehicle is |

Slots, prices, weather, capacity and choices are simulated. Each slot gets an appeal score from its price, peak hour, lead time and failure risk, plus random taste. Softmax turns the scores into probabilities, and one slot is drawn.

Two design assumptions matter most, both in `ml/config.py`:

- **Prices vary by up to ±20% at random**, so price is not just a copy of peak hours.
- **Paying 20% more than the average price cancels the appeal of a peak slot.**

### Validation

- Orders are split by date: 85% train, 7.5% validation, 7.5% test. An order's three slots always stay together.
- Models are tuned and selected with five expanding time windows inside the training data.
- Medians, encoders and scalers are fitted on training data only.
- The selection rule was fixed in advance: use the simplest model that is not measurably worse than the best.

### Pricing

```
score = expected revenue − 0.15 × average price × expected fullness
```

- The average price of an order never changes. Simulated customers always choose one of three slots, so the data cannot show who would leave if every price rose.
- A price moves by at most 20%, and stays between 0.5 and 2.5 times the base shipping cost.
- A slot that is at least 75% full is never made cheaper.
- The 0.15 weight was chosen by simulation on training-period orders.

## Run it

Needs Python 3.10 to 3.13.

```bash
git clone https://github.com/RithanyaSivabalakrishnan/SlotWise.git
cd SlotWise
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

uvicorn api.app:app --reload     # dashboard: http://127.0.0.1:8000
python -m pytest                 # uses a small sample if the full dataset is missing
```

The trained model is in the repository, so the dashboard works straight away.

<details>
<summary>Rebuild the data and model from scratch</summary>

Put the source files in `ml/data/raw/`: `E-Commerce Order Fulfillment Dataset (50K Records).csv`, `Delivery_Logistics.csv`, `XY.xlsx` and `TW.xlsx`. Then run:

```bash
python -m ml.features.clean_ecom_orders
python -m ml.features.prepare_vrp_templates
python -m ml.features.build_operational_reference
python -m ml.features.generate_candidate_slots
python -m ml.features.generate_prices_and_labels
python -m ml.features.validate_final_dataset

python -m ml.training.tune                  # about 3 minutes
python -m ml.training.train
python -m ml.evaluation.evaluate_model
python -m ml.evaluation.simulate_pricing
```

</details>

## Deploy on Vercel

The live demo runs on Vercel, which redeploys it on every merge to `main`. No environment variables are needed.

- `requirements.txt` holds only the packages the API needs, about 270 MB installed. Vercel allows 500 MB.
- `app.py` is where Vercel looks for the app. It only imports `api/app.py`. Do not add a `pyproject.toml`, because Vercel would then ignore `requirements.txt`.
- `vercel.json` selects the FastAPI preset, and `.vercelignore` leaves out tests and data.
- The first visit after a quiet period is slower, because the server has to start.

## API

Interactive documentation is at `/docs`.

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/predict-choice` | Chance of each of three slots being chosen |
| `POST /v1/recommend-order-prices` | Prices for all three slots together |
| `POST /v1/recommend-price` | Price and price curve for one slot; add `other_slots` for exact results |
| `POST /v1/predict-slot` | Approximate chance for one slot on its own |
| `GET /v1/model-info`, `GET /v1/test-metrics`, `GET /v1/experimentation-data` | Model details and results |
| `GET /health` | Returns 503 if the model is not loaded |

## Project structure

```
app.py                                Entry point for Vercel
api/app.py                            API routes
api/schemas.py                        Input and output checks
api/static/index.html                 Dashboard
ml/config.py                          Paths, features and design assumptions
ml/features/                          Data generation and checks
ml/features/choice_set.py             Features shared by training and the API
ml/training/conditional_logit.py      The model
ml/training/tune.py                   XGBoost tuning with Optuna
ml/training/train.py                  Time-based validation and model selection
ml/evaluation/evaluate_model.py       Test-set evaluation
ml/evaluation/simulate_pricing.py     Pricing policy comparison
ml/pricing/recommender.py             Pricing policy
ml/artifacts/                         Saved model and results
requirements.txt                      Packages for the API
requirements-dev.txt                  Extra packages for training and tests
tests/                                Automated tests
```

## What went wrong first

An earlier version reported **74.9% Top-1 accuracy**. That number came from a bug: the label generator reset its random seed for every order, so the middle slot won three times in four. A rule that always picked the middle slot scored exactly the same as the model.

The clue was that XGBoost and logistic regression had identical accuracy. The fix lowered the score to about 42%, close to the best possible. A test now compares how often slots are chosen with how often they should be.

## Limitations

- The simulator is a logit model, which favours the conditional logit. On real data the best model could differ.
- Customers in the simulation never leave, so SlotWise cannot say how a price increase affects lost orders.
- Van fullness is random and does not build up from earlier bookings.
- Pricing results depend on the assumed price sensitivity. If customers cared half as much about price, the fixed rules would earn more.
- Delivery costs are not included.

The next step would be real checkout data, followed by a small controlled price test.
