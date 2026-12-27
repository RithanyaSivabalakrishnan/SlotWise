"""The README must show the same numbers as the saved results."""

import json
from pathlib import Path

from ml.config import CAPACITY_WEIGHT, PRICING_SIMULATION_FILE, TEST_METRICS_FILE

README = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")


def test_readme_matches_model_results():
    models = json.loads(TEST_METRICS_FILE.read_text(encoding="utf-8"))["baselines_comparison"]
    for name in ("conditional_logit", "logistic_regression", "xgboost_tuned", "best_possible"):
        assert f"{models[name]['top1_accuracy']:.1%}" in README, name
        assert f"{models[name]['choice_set_log_loss']:.4f}" in README, name


def test_readme_matches_pricing_results():
    policies = json.loads(PRICING_SIMULATION_FILE.read_text(encoding="utf-8"))["test_period"]
    for name, result in policies.items():
        assert f"${result['revenue_per_order']:.2f}" in README, name
        assert f"{result['evening_share']:.1%}" in README, name
        assert f"{result['nearly_full_share']:.1%}" in README, name
    assert f"{CAPACITY_WEIGHT} × average price" in README
