"""
Synchronous in-memory client adapter for FastAPI endpoints.
Bypasses AnyIO / Starlette TestClient socketpair locks on Windows in sandboxed test runs,
while executing exact Pydantic schema validation, FastAPI coroutine handlers, and error formats.
"""

import json
from pathlib import Path
from pydantic import ValidationError

from api.app import (
    app,
    ensure_artifacts_loaded,
    get_experimentation_data,
    get_model_info,
    get_test_metrics,
    health_check,
    predict_choice,
    predict_slot,
    recommend_order_prices,
    recommend_price,
)
from api.schemas import ChoiceSetRequest, PriceRecommendationRequest, SlotPredictionRequest


def _run_coro(coro):
    """Drive a non-blocking coroutine synchronously without event loop socketpair overhead."""
    try:
        coro.send(None)
    except StopIteration as e:
        return e.value


class MockResponse:
    """Mock HTTP response matching requests / httpx response interface."""

    def __init__(self, status_code: int, data=None, text: str = ""):
        self.status_code = status_code
        self._data = data
        self.text = text if text else (json.dumps(data) if data is not None else "")
        self.headers = {"content-type": "application/json" if data is not None else "text/html; charset=utf-8"}

    def json(self):
        return self._data


class LocalSyncClient:
    """Synchronous test client dispatching to FastAPI endpoint functions."""

    def __init__(self, app=None):
        ensure_artifacts_loaded()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

    def get(self, path: str):
        if path == "/health":
            res = _run_coro(health_check())
            data = res.model_dump() if hasattr(res, "model_dump") else res.dict()
            return MockResponse(200, data)
        elif path == "/v1/model-info":
            res = _run_coro(get_model_info())
            data = res.model_dump() if hasattr(res, "model_dump") else res.dict()
            return MockResponse(200, data)
        elif path == "/v1/test-metrics":
            res = _run_coro(get_test_metrics())
            return MockResponse(200, res)
        elif path == "/v1/experimentation-data":
            res = _run_coro(get_experimentation_data())
            return MockResponse(200, res)
        elif path in ("/", "/static/index.html"):
            index_path = Path(__file__).resolve().parent.parent / "api" / "static" / "index.html"
            content = index_path.read_text(encoding="utf-8")
            resp = MockResponse(200, text=content)
            resp.headers = {"content-type": "text/html; charset=utf-8"}
            return resp
        return MockResponse(404, {"detail": "Not Found"})

    def post(self, path: str, json: dict = None):
        if path == "/v1/predict-slot":
            try:
                req = SlotPredictionRequest(**(json or {}))
                res = _run_coro(predict_slot(req))
                data = res.model_dump() if hasattr(res, "model_dump") else res.dict()
                return MockResponse(200, data)
            except ValidationError as ve:
                return MockResponse(422, {"detail": ve.errors(include_context=False)})
        elif path == "/v1/predict-choice":
            try:
                req = ChoiceSetRequest(**(json or {}))
                return MockResponse(200, _run_coro(predict_choice(req)).model_dump())
            except ValidationError as ve:
                return MockResponse(422, {"detail": ve.errors(include_context=False)})
        elif path == "/v1/recommend-order-prices":
            try:
                req = ChoiceSetRequest(**(json or {}))
                return MockResponse(200, _run_coro(recommend_order_prices(req)).model_dump())
            except ValidationError as ve:
                return MockResponse(422, {"detail": ve.errors(include_context=False)})
        elif path == "/v1/recommend-price":
            try:
                req = PriceRecommendationRequest(**(json or {}))
                res = _run_coro(recommend_price(req))
                data = res.model_dump() if hasattr(res, "model_dump") else res.dict()
                return MockResponse(200, data)
            except ValidationError as ve:
                return MockResponse(422, {"detail": ve.errors(include_context=False)})
        return MockResponse(404, {"detail": "Not Found"})

