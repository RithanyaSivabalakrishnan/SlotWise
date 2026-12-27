"""
SlotWise FastAPI application.
Provides endpoints for health checks, model metadata, slot choice probability prediction,
dynamic price recommendations, and the operations dashboard.
"""

import json
import logging
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    ChoiceSetRequest,
    ChoiceSetResponse,
    HealthResponse,
    ModelInfoResponse,
    OrderPricesResponse,
    PriceRecommendationRequest,
    PriceRecommendationResponse,
    SlotPredictionRequest,
    SlotPredictionResponse,
)
from ml.config import (
    ARTIFACTS,
    MODEL_FEATURES,
    MODEL_METADATA_FILE,
    MODEL_PIPELINE_FILE,
    REGION_MEDIANS_FILE,
    TEST_METRICS_FILE,
)
from ml.pricing.recommender import PricingPolicyConfig, SlotPriceRecommender

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("slotwise.api")

# Singleton state for lifecycle caching
ml_state: Dict[str, Any] = {
    "pipeline": None,
    "metadata": {},
    "test_metrics": {},
    "recommender": None,
}


def ensure_artifacts_loaded():
    """Ensure artifacts are loaded, supporting both standard uvicorn and serverless runtimes."""
    if ml_state["pipeline"] is None and MODEL_PIPELINE_FILE.exists():
        try:
            ml_state["pipeline"] = joblib.load(MODEL_PIPELINE_FILE)
            region_medians = None
            if REGION_MEDIANS_FILE.exists():
                with open(REGION_MEDIANS_FILE, "r", encoding="utf-8") as f:
                    region_medians = json.load(f)
            ml_state["recommender"] = SlotPriceRecommender(ml_state["pipeline"], region_medians)
            logger.info("Successfully loaded trained pipeline via ensure_artifacts_loaded.")
        except Exception as e:
            logger.error(f"Error loading pipeline: {e}")

    if not ml_state["metadata"] and MODEL_METADATA_FILE.exists():
        try:
            with open(MODEL_METADATA_FILE, "r", encoding="utf-8") as f:
                ml_state["metadata"] = json.load(f)
            logger.info("Loaded model metadata via ensure_artifacts_loaded.")
        except Exception as e:
            logger.warning(f"Error loading metadata: {e}")

    if not ml_state["test_metrics"] and TEST_METRICS_FILE.exists():
        try:
            with open(TEST_METRICS_FILE, "r", encoding="utf-8") as f:
                ml_state["test_metrics"] = json.load(f)
            logger.info("Loaded test metrics via ensure_artifacts_loaded.")
        except Exception as e:
            logger.warning(f"Error loading test metrics: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load machine learning artifacts once at startup with explicit error capture."""
    logger.info("Initializing SlotWise ML inference service...")
    
    ensure_artifacts_loaded()
    if ml_state["pipeline"] is None:
        logger.warning(f"CRITICAL: Model pipeline not available at {MODEL_PIPELINE_FILE}")

    yield
    logger.info("Shutting down SlotWise ML inference service.")



app = FastAPI(
    title="SlotWise Delivery Slot Dynamic Pricing API",
    description="Probabilistic delivery-slot choice modeling and transparent price recommendation.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = Path(__file__).resolve().parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """System health and availability endpoint."""
    return HealthResponse(
        status="ok",
        service="SlotWise Dynamic Pricing API",
        version="1.0.0",
    )


@app.get("/v1/model-info", response_model=ModelInfoResponse, tags=["Model"])
async def get_model_info():
    """Retrieve active model architecture, metadata, and held-out test metrics."""
    ensure_artifacts_loaded()
    if ml_state["pipeline"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifact is not loaded. Train the model first via 'python -m ml.training.train'.",
        )

    # Dynamic reload from disk so metrics updates in test_metrics.json are immediately reflected
    if TEST_METRICS_FILE.exists():
        try:
            with open(TEST_METRICS_FILE, "r", encoding="utf-8") as f:
                ml_state["test_metrics"] = json.load(f)
        except Exception as e:
            logger.warning(f"Error reading test metrics file: {e}")

    if MODEL_METADATA_FILE.exists():
        try:
            with open(MODEL_METADATA_FILE, "r", encoding="utf-8") as f:
                ml_state["metadata"] = json.load(f)
        except Exception as e:
            logger.warning(f"Error reading metadata file: {e}")

    metadata = ml_state.get("metadata", {})
    test_metrics = ml_state.get("test_metrics", {})

    return ModelInfoResponse(
        model_version=metadata.get("model_version", "unknown"),
        winning_model=metadata.get("winning_model", "XGBoost"),
        is_calibrated=metadata.get("is_calibrated", False),
        feature_count=len(MODEL_FEATURES),
        features=MODEL_FEATURES,
        created_at_utc=metadata.get("created_at_utc", "Unknown"),
        test_metrics=test_metrics,
        synthetic_data_limitation=(
            "Model is evaluated on semi-synthetic choice events derived from simulated utility functions. "
            "Metrics reflect agreement with simulated customer preferences rather than verified live transactions."
        ),
    )


@app.get("/v1/test-metrics", tags=["Model"])
async def get_test_metrics():
    """Retrieve raw held-out test evaluation metrics directly from test_metrics.json."""
    if TEST_METRICS_FILE.exists():
        try:
            with open(TEST_METRICS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                ml_state["test_metrics"] = data
                return data
        except Exception as e:
            logger.warning(f"Error reading test_metrics.json: {e}")
    return ml_state.get("test_metrics", {})


@app.get("/v1/experimentation-data", tags=["Model"])
async def get_experimentation_data():
    """
    Retrieve intermediate ML experiment results:
    Feature selection algorithmic scores, correlation heatmap data,
    train/test split sensitivity benchmarks, hyperparameter trials log,
    and operational score formula evolution.
    """
    results = {}
    files_map = {
        "feature_selection": ARTIFACTS / "feature_selection_results.json",
        "feature_correlation": ARTIFACTS / "feature_correlation.json",
        "split_experiments": ARTIFACTS / "split_experiments.json",
        "hyperparameter_tuning": ARTIFACTS / "hyperparameter_tuning.json",
        "operational_score_evolution": ARTIFACTS / "operational_score_evolution.json",
    }

    for key, file_path in files_map.items():
        if file_path.exists():
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    results[key] = json.load(f)
            except Exception as e:
                logger.warning(f"Error loading {file_path.name}: {e}")
                results[key] = {}
        else:
            results[key] = {}

    def _sanitize(val):
        if isinstance(val, float):
            return 0.0 if (math.isnan(val) or math.isinf(val)) else val
        elif isinstance(val, dict):
            return {k: _sanitize(v) for k, v in val.items()}
        elif isinstance(val, list):
            return [_sanitize(x) for x in val]
        return val

    return _sanitize(results)


@app.post("/v1/predict-slot", response_model=SlotPredictionResponse, tags=["Prediction"])
async def predict_slot(request: SlotPredictionRequest):
    """
    Predict the probability that a customer chooses this specific candidate delivery slot.
    Returns estimated probability p_booked between 0.0 and 1.0.
    """
    ensure_artifacts_loaded()
    if ml_state["pipeline"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model inference pipeline is not loaded.",
        )

    try:
        features_dict = request.to_model_features()
        df_input = pd.DataFrame([features_dict])[MODEL_FEATURES]
        probabilities = ml_state["pipeline"].predict_proba(df_input)[:, 1]
        p_booked = round(float(probabilities[0]), 4)

        model_version = ml_state["metadata"].get("model_version", "unknown")

        return SlotPredictionResponse(
            p_booked=p_booked,
            model_version=model_version,
            disclaimer="Estimated selection probability based on semi-synthetic choice model for decision support.",
        )
    except Exception as e:
        logger.error(f"Inference error in predict_slot: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference computation error: {str(e)}",
        )


@app.post("/v1/predict-choice", response_model=ChoiceSetResponse, tags=["Prediction"])
async def predict_choice(request: ChoiceSetRequest):
    """
    Predict which of the three offered slots a customer will choose.
    Probabilities add up to 1, because exactly one slot is chosen.
    """
    ensure_artifacts_loaded()
    if ml_state["recommender"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model inference pipeline is not loaded.",
        )

    probabilities = ml_state["recommender"].predict_choice_set(
        [slot.to_model_features() for slot in request.slots]
    )
    return ChoiceSetResponse(
        probabilities=[round(p, 4) for p in probabilities],
        most_likely_index=probabilities.index(max(probabilities)),
        model_version=ml_state["metadata"].get("model_version", "unknown"),
        disclaimer="Estimated selection probabilities based on semi-synthetic choice model for decision support.",
    )


@app.post("/v1/recommend-price", response_model=PriceRecommendationResponse, tags=["Pricing"])
async def recommend_price(request: PriceRecommendationRequest):
    """
    Recommend a transparent dynamic slot price by evaluating candidate prices across a bounded range.
    Balances expected shipping revenue with pre-booking slot utilization.
    """
    ensure_artifacts_loaded()
    if ml_state["recommender"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Price recommendation engine is not loaded.",
        )

    try:
        policy_config = PricingPolicyConfig(
            min_price_multiplier=request.min_price_multiplier or 0.5,
            max_price_multiplier=request.max_price_multiplier or 2.5,
            n_steps=request.n_steps or 16,
        )

        slot_data = request.slot.to_model_features()
        other_slots = [s.to_model_features() for s in request.other_slots or []]
        res = ml_state["recommender"].recommend_price(slot_data, policy_config, other_slots)
        model_version = ml_state["metadata"].get("model_version", "unknown")

        return PriceRecommendationResponse(
            recommended_price=res.recommended_price,
            current_price=res.current_price,
            current_probability=res.current_probability,
            recommended_probability=res.recommended_probability,
            evaluated_range=res.evaluated_range,
            candidate_curve=[
                {
                    "price": pt.price,
                    "predicted_probability": pt.predicted_probability,
                    "expected_revenue": pt.expected_revenue,
                    "operational_score": pt.operational_score,
                }
                for pt in res.candidate_curve
            ],
            policy_explanation=res.policy_explanation,
            decision_support_disclaimer=res.decision_support_disclaimer,
            used_full_choice_set=res.used_full_choice_set,
            model_version=model_version,
        )
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(ve))
    except Exception as e:
        logger.error(f"Pricing recommendation error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pricing recommendation calculation error: {str(e)}",
        )


@app.post("/v1/recommend-order-prices", response_model=OrderPricesResponse, tags=["Pricing"])
async def recommend_order_prices(request: ChoiceSetRequest):
    """
    Recommend prices for all three slots of an order together.
    The average price stays the same (to the cent) unless a current price breaks the limits.
    """
    ensure_artifacts_loaded()
    recommender = ml_state["recommender"]
    if recommender is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Price recommendation engine is not loaded.",
        )

    slots = [slot.to_model_features() for slot in request.slots]
    current = [slot["slot_price"] for slot in slots]
    recommended = recommender.recommend_order_prices(pd.DataFrame(slots))[0][0].tolist()
    before = recommender.predict_choice_set(slots)
    after = recommender.predict_choice_set(
        [{**slot, "slot_price": price} for slot, price in zip(slots, recommended)]
    )
    return OrderPricesResponse(
        slots=[
            {
                "current_price": round(c, 2),
                "recommended_price": round(r, 2),
                "current_probability": round(b, 4),
                "recommended_probability": round(a, 4),
            }
            for c, r, b, a in zip(current, recommended, before, after)
        ],
        average_price=round(sum(recommended) / len(recommended), 2),
        current_expected_revenue=round(sum(p * q for p, q in zip(current, before)), 2),
        recommended_expected_revenue=round(sum(p * q for p, q in zip(recommended, after)), 2),
        model_version=ml_state["metadata"].get("model_version", "unknown"),
        disclaimer="Decision support only, based on simulated customers. It does not predict real revenue.",
    )


# Dashboard HTML Endpoint
@app.get("/", response_class=HTMLResponse, tags=["Dashboard"])
async def get_dashboard():
    """Render the SlotWise Operations Dashboard."""
    dashboard_file = Path(__file__).resolve().parent / "static" / "index.html"
    if dashboard_file.exists():
        with open(dashboard_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(
        content="<h1>SlotWise API</h1><p>Dashboard file not found. Visit <a href='/docs'>/docs</a>.</p>"
    )
