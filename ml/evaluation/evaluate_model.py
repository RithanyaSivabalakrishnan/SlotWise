"""
Evaluate the saved delivery-slot choice model once on the held-out test split.

Reports ranking and probability metrics, compares every candidate model with the best
score any model could reach on this simulated data, and audits stability and calibration.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.config import (
    EVALUATION_REPORT_FILE,
    FEATURE_IMPORTANCE_FILE,
    FINAL_DATASET_FILE,
    MODEL_FEATURES,
    MODEL_METADATA_FILE,
    MODEL_PIPELINE_FILE,
    RANDOM_SEED,
    TARGET,
    TEST_METRICS_FILE,
    UTILITY_NOISE_SCALE,
)
from ml.features.choice_set import choice_probabilities, engineer_within_order_features
from ml.features.generate_prices_and_labels import observable_utility
from ml.training.train import (
    MODEL_LABELS,
    MODELS_BY_SIMPLICITY,
    fit_model,
    fit_transform_region_slot_median,
    load_xgb_params,
    order_log_losses,
    paired_bootstrap_interval,
    score_model,
)


def best_possible_probabilities(full_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """
    Choice probabilities from someone who knows the simulator's true formula but not
    each customer's random taste. No model can reliably beat this on simulated data.
    """
    utility = observable_utility(full_df).loc[test_df.index].to_numpy()
    codes = pd.factorize(test_df["order_id"])[0]
    rng = np.random.default_rng(RANDOM_SEED)
    total, n_draws = np.zeros(len(test_df)), 500
    for _ in range(n_draws):
        weight = np.exp(utility + rng.gumbel(0, UTILITY_NOISE_SCALE, len(utility)))
        total += weight / np.bincount(codes, weights=weight)[codes]
    return total / n_draws


def feature_importance(pipeline: Any, sample_df: pd.DataFrame) -> Tuple[str, List[Dict[str, Any]]]:
    """Mean absolute SHAP value per feature. Exact and simple for linear models."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    transformed = np.asarray(preprocessor.transform(sample_df), dtype=float)
    if hasattr(classifier, "coef_"):
        method = "Linear SHAP: |coefficient x (value - average)|"
        values = (transformed - transformed.mean(axis=0)) * np.ravel(classifier.coef_)
    else:
        import shap

        method = "SHAP TreeExplainer"
        values = shap.TreeExplainer(classifier)(transformed).values
    mean_abs = np.abs(values).mean(axis=0)
    names = [n.split("__", 1)[-1] for n in preprocessor.get_feature_names_out()]
    return method, [
        {"feature": names[i], "mean_absolute_shap": round(float(mean_abs[i]), 4)}
        for i in np.argsort(mean_abs)[::-1][:20]
    ]


def evaluate_choice_sets(df: pd.DataFrame, scores: np.ndarray) -> Dict[str, float]:
    """
    Compute order-level choice metrics: Top-1, Top-2, MRR, and Choice-set log loss.
    """
    eval_df = df[["order_id", TARGET]].copy()
    eval_df["score"] = scores

    # Normalized within-order choice probability: sum to 1.0 per order
    order_sum = eval_df.groupby("order_id")["score"].transform("sum")
    eval_df["norm_prob"] = np.where(order_sum > 0, eval_df["score"] / order_sum, 1.0 / 3.0)

    # Within-order ranking (highest score gets rank 1)
    eval_df["rank"] = eval_df.groupby("order_id")["score"].rank(ascending=False, method="first")

    selected = eval_df[eval_df[TARGET] == 1]
    top1 = float((selected["rank"] == 1).mean())
    top2 = float((selected["rank"] <= 2).mean())
    mrr = float((1.0 / selected["rank"]).mean())

    clipped_prob = np.clip(selected["norm_prob"].values, 1e-15, 1.0)
    choice_log_loss = float(-np.mean(np.log(clipped_prob)))

    return {
        "top1_accuracy": round(top1, 4),
        "top2_accuracy": round(top2, 4),
        "mean_reciprocal_rank": round(mrr, 4),
        "choice_set_log_loss": round(choice_log_loss, 4),
    }


def evaluate_rule_policy(df: pd.DataFrame, rank_col: str, ascending: bool = True) -> Dict[str, float]:
    """Evaluate deterministic ranking rules (e.g. lowest price)."""
    eval_df = df[["order_id", TARGET, rank_col]].copy()
    eval_df["rank"] = eval_df.groupby("order_id")[rank_col].rank(ascending=ascending, method="first")
    selected = eval_df[eval_df[TARGET] == 1]
    top1 = float((selected["rank"] == 1).mean())
    top2 = float((selected["rank"] <= 2).mean())
    mrr = float((1.0 / selected["rank"]).mean())
    return {
        "top1_accuracy": round(top1, 4),
        "top2_accuracy": round(top2, 4),
        "mean_reciprocal_rank": round(mrr, 4),
    }


def evaluate_test_set() -> Dict[str, Any]:
    """Run comprehensive evaluation on the held-out test dataset."""
    print("=" * 65)
    print("FROZEN MODEL EVALUATION ON HELD-OUT TEST SPLIT")
    print("=" * 65)

    print(f"Loading pipeline from {MODEL_PIPELINE_FILE}...")
    pipeline = joblib.load(MODEL_PIPELINE_FILE)

    print(f"Loading test split from {FINAL_DATASET_FILE}...")
    df = pd.read_parquet(FINAL_DATASET_FILE)
    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()

    # Recompute price_vs_region_slot_median using train-only medians (leak-free)
    print("Applying train-only region-slot price medians to test split...")
    train_df, test_df = fit_transform_region_slot_median(train_df, test_df)

    # Apply within-order contrast feature engineering (same as training pipeline)
    print("Engineering within-order contrast features for train & test splits...")
    train_df = engineer_within_order_features(train_df)
    test_df = engineer_within_order_features(test_df)

    if len(test_df) == 0:
        raise ValueError("No test data found in final dataset!")

    y_test = test_df[TARGET].values

    test_rows = len(test_df)
    test_orders = test_df["order_id"].nunique()
    test_positive_count = int(np.sum(y_test))
    baseline_pr_auc = float(np.mean(y_test))

    print(f"Test split: {test_rows:,} candidate slots across {test_orders:,} unique orders.")
    print(f"Observed positive rate (random baseline PR-AUC): {baseline_pr_auc:.4f}")

    # Generate probabilities on test set
    y_test_proba = choice_probabilities(pipeline, test_df, MODEL_FEATURES)
    clipped_proba = np.clip(y_test_proba, 1e-15, 1.0 - 1e-15)

    # 1. Row-level metrics
    pr_auc = float(round(average_precision_score(y_test, y_test_proba), 4))
    roc_auc = float(round(roc_auc_score(y_test, y_test_proba), 4))
    brier_score = float(round(brier_score_loss(y_test, y_test_proba), 4))
    loss = float(round(log_loss(y_test, clipped_proba), 4))

    print("\n1. Row-Level Classification Metrics:")
    print(f"   PR-AUC:      {pr_auc:.4f} (Baseline: {baseline_pr_auc:.4f}, Lift: {pr_auc - baseline_pr_auc:+.4f})")
    print(f"   ROC-AUC:     {roc_auc:.4f}")
    print(f"   Brier Score: {brier_score:.4f}")
    print(f"   Log Loss:    {loss:.4f}")

    # 2. Choice-set metrics
    choice_metrics = evaluate_choice_sets(test_df, y_test_proba)
    print("\n2. Order Choice-Set Metrics (3 candidates per order):")
    print(f"   Top-1 Choice Accuracy: {choice_metrics['top1_accuracy']:.4f}")
    print(f"   Top-2 Choice Accuracy: {choice_metrics['top2_accuracy']:.4f}")
    print(f"   Mean Reciprocal Rank:  {choice_metrics['mean_reciprocal_rank']:.4f}")
    print(f"   Choice-Set Log Loss:   {choice_metrics['choice_set_log_loss']:.4f}")

    # Verify probability normalization
    test_df["score"] = y_test_proba
    order_sums = test_df.groupby("order_id")["score"].transform("sum")
    test_df["norm_prob"] = test_df["score"] / order_sums
    norm_sums = test_df.groupby("order_id")["norm_prob"].sum()
    all_sum_to_one = bool(np.allclose(norm_sums.values, 1.0))
    print(f"   Normalized probabilities sum to 1.0 per order: {all_sum_to_one}")

    # 3. Baselines on Test Set
    random_baseline = {
        "top1_accuracy": 0.3333,
        "top2_accuracy": 0.6667,
        "mean_reciprocal_rank": 0.6111,
        "choice_set_log_loss": round(float(-np.log(1 / 3)), 4),
        "pr_auc": baseline_pr_auc,
        "roc_auc": 0.5000,
        "brier_score": 0.2222,
    }
    lowest_price_baseline = evaluate_rule_policy(test_df, "slot_price", ascending=True)
    highest_price_baseline = evaluate_rule_policy(test_df, "slot_price", ascending=False)

    # Every candidate model, refitted on train only, plus the best possible score.
    with open(MODEL_METADATA_FILE, "r", encoding="utf-8") as f:
        selected_name = json.load(f)["selected_model"]
    xgb_params = load_xgb_params()
    model_scores, order_losses = {}, {}
    for name in MODELS_BY_SIMPLICITY:
        fitted = pipeline if name == selected_name else fit_model(name, train_df, xgb_params)
        probabilities = choice_probabilities(fitted, test_df, MODEL_FEATURES)
        model_scores[name] = score_model(test_df, probabilities)
        order_losses[name] = order_log_losses(test_df, probabilities).to_numpy()
    ceiling = score_model(test_df, best_possible_probabilities(df, test_df))

    top1 = choice_metrics["top1_accuracy"]
    top1_margin = round(1.96 * float(np.sqrt(top1 * (1 - top1) / test_orders)), 4)
    loss_low, loss_high = paired_bootstrap_interval(order_losses[selected_name] - np.log(3))
    uncertainty = {
        "top1_95_margin": top1_margin,
        "log_loss_vs_random_95_interval": [round(loss_low, 4), round(loss_high, 4)],
    }

    print("\n3. Comparison on Test Set (Top-1 | choice-set log loss):")
    print(f"   Uniform random:       {random_baseline['top1_accuracy']:.4f} | {random_baseline['choice_set_log_loss']:.4f}")
    print(f"   Lowest price rule:    {lowest_price_baseline['top1_accuracy']:.4f} |")
    print(f"   Highest price rule:   {highest_price_baseline['top1_accuracy']:.4f} |")
    for name in MODELS_BY_SIMPLICITY:
        mark = " <- selected" if name == selected_name else ""
        print(f"   {MODEL_LABELS[name]:<21} {model_scores[name]['top1_accuracy']:.4f} | {model_scores[name]['choice_set_log_loss']:.4f}{mark}")
    print(f"   Best possible:        {ceiling['top1_accuracy']:.4f} | {ceiling['choice_set_log_loss']:.4f}")
    print(f"   Top-1 95% margin: +/-{top1_margin:.4f}; log loss vs random: {uncertainty['log_loss_vs_random_95_interval']}")

    # 4. Threshold-dependent metrics
    def compute_threshold_metrics(threshold: float) -> Dict[str, Any]:
        preds = (y_test_proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        return {
            "threshold": threshold,
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "accuracy": round(float((tp + tn) / (tp + tn + fp + fn)), 4),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "true_negatives": int(tn),
            "false_negatives": int(fn),
            "predicted_positive_rate": round(float(np.mean(preds)), 4),
        }

    threshold_050 = compute_threshold_metrics(0.50)
    threshold_prior = compute_threshold_metrics(round(baseline_pr_auc, 3))

    # 5. Calibration Deciles
    prob_true, prob_pred = calibration_curve(y_test, y_test_proba, n_bins=10, strategy="quantile")
    calibration_points = [
        {"mean_predicted_prob": round(float(p_pred), 4), "fraction_positives": round(float(p_true), 4)}
        for p_pred, p_true in zip(prob_pred, prob_true)
    ]

    # 6. Subgroup and Temporal Stability Audits
    print("\n4. Running Subgroup and Temporal Stability Audits...")
    subgroup_reports: Dict[str, List[Dict[str, Any]]] = {}

    # Temporal stability: split test set chronologically into two periods
    test_dates = test_df["order_date"]
    midpoint_date = test_dates.quantile(0.5)
    test_df["temporal_subgroup"] = np.where(
        test_df["order_date"] < midpoint_date,
        f"Early Test ({test_dates.min().strftime('%Y-%m-%d')} to {midpoint_date.strftime('%Y-%m-%d')})",
        f"Late Test ({midpoint_date.strftime('%Y-%m-%d')} to {test_dates.max().strftime('%Y-%m-%d')})",
    )

    # Price terciles
    test_df["price_tier"] = pd.qcut(test_df["slot_price"], q=3, labels=["Low Price", "Mid Price", "High Price"])

    audit_dimensions = [
        ("temporal_subgroup", "Temporal Period"),
        ("customer_region", "Customer Region"),
        ("shipping_mode", "Shipping Mode"),
        ("is_peak_slot", "Peak vs Off-Peak"),
        ("price_tier", "Slot Price Tercile"),
    ]

    for col, dim_name in audit_dimensions:
        dim_results = []
        for val, group in test_df.groupby(col, observed=True):
            g_y = group[TARGET].values
            g_scores = group["score"].values
            g_pr_auc = float(round(average_precision_score(g_y, g_scores), 4))
            g_brier = float(round(brier_score_loss(g_y, g_scores), 4))
            
            # Choice metrics if complete orders exist
            g_choice = evaluate_choice_sets(group, g_scores) if group.groupby("order_id").size().max() == 3 else {}

            dim_results.append({
                "subgroup": str(val),
                "order_count": int(group["order_id"].nunique()),
                "offer_count": int(len(group)),
                "positive_rate": round(float(np.mean(g_y)), 4),
                "pr_auc": g_pr_auc,
                "brier_score": g_brier,
                "top1_accuracy": g_choice.get("top1_accuracy", None),
                "mrr": g_choice.get("mean_reciprocal_rank", None),
            })
        subgroup_reports[dim_name] = dim_results

    # 7. Feature importance
    importance_method, shap_summary = feature_importance(
        pipeline, test_df[MODEL_FEATURES].iloc[:1000]
    )

    # Lead-time collinearity investigation findings
    lead_time_audit = {
        "is_future_leakage": False,
        "availability_at_checkout": "Available at checkout (order placement timestamp to slot start)",
        "relationship_with_slot_start_hour": "lead_time_hours == 24 + slot_start_hour (correlation = 1.000)",
        "explanation": (
            "Simulated orders are placed at midnight for next-day delivery, so lead time is just the "
            "start hour plus 24. It is known at checkout, so it is not leakage."
        ),
    }

    # Compile comprehensive machine-readable metrics
    metrics_payload = {
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_split": "test",
        "split_date_range": {
            "min_order_date": str(test_df["order_date"].min().date()),
            "max_order_date": str(test_df["order_date"].max().date()),
        },
        "sample_counts": {
            "test_offers": test_rows,
            "test_orders": test_orders,
            "test_positives": test_positive_count,
            "candidates_per_order": 3,
        },
        "row_level_metrics": {
            "pr_auc": pr_auc,
            "baseline_pr_auc": baseline_pr_auc,
            "pr_auc_lift": round(pr_auc - baseline_pr_auc, 4),
            "roc_auc": roc_auc,
            "brier_score": brier_score,
            "log_loss": loss,
        },
        "choice_set_metrics": choice_metrics,
        "normalized_probabilities_sum_to_one": all_sum_to_one,
        "baselines_comparison": {
            "uniform_random": random_baseline,
            "always_lowest_price": lowest_price_baseline,
            "always_highest_price": highest_price_baseline,
            **model_scores,
            "best_possible": ceiling,
            "model_performance": {**choice_metrics, "pr_auc": pr_auc, "roc_auc": roc_auc, "brier_score": brier_score},
        },
        "selected_model": selected_name,
        "uncertainty": uncertainty,
        "threshold_metrics": {
            "threshold_0_50": threshold_050,
            "threshold_prior_0_333": threshold_prior,
        },
        "calibration_curve_deciles": calibration_points,
        "subgroup_stability_audits": subgroup_reports,
        "lead_time_investigation": lead_time_audit,
        "top_shap_features": shap_summary,
        "synthetic_data_limitation": (
            "The test split contains semi-synthetic choice events derived from simulated utility functions. "
            "Evaluation metrics reflect model fidelity to the generating process, not verified human checkout behavior."
        ),
    }

    # Save metrics JSON
    with open(TEST_METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"\nMachine-readable metrics saved to {TEST_METRICS_FILE}")

    # Save SHAP feature importance JSON
    feature_importance_payload = {
        "method": importance_method,
        "interpretation_disclaimer": "Feature importances represent model associations, not causal effects.",
        "top_features": shap_summary,
        "lead_time_audit": lead_time_audit,
    }
    with open(FEATURE_IMPORTANCE_FILE, "w", encoding="utf-8") as f:
        json.dump(feature_importance_payload, f, indent=2)
    print(f"Feature importance saved to {FEATURE_IMPORTANCE_FILE}")

    model_rows = "\n".join(
        f"| **{MODEL_LABELS[name]}{' (selected)' if name == selected_name else ''}** | "
        + " | ".join(
            f"{model_scores[name][m]:.4f}"
            for m in ("top1_accuracy", "top2_accuracy", "mean_reciprocal_rank", "choice_set_log_loss", "pr_auc", "brier_score")
        )
        + " |"
        for name in MODELS_BY_SIMPLICITY
    )

    # Generate comprehensive Markdown Evaluation Report
    report_md = f"""# SlotWise Model Evaluation & Audit Report

**Evaluation Timestamp (UTC):** {metrics_payload['evaluation_timestamp_utc']}  
**Evaluated Split:** Held-out Test Set (`split == 'test'`)  
**Split Time Period:** {metrics_payload['split_date_range']['min_order_date']} to {metrics_payload['split_date_range']['max_order_date']}  
**Sample Size:** {test_rows:,} candidate slot offers ({test_orders:,} unique orders, 3 candidates per order)  
**Selected Slots:** {test_positive_count:,} (Positive rate = {baseline_pr_auc:.4f})  

---

## 1. Executive Summary: Row-Level vs. Choice-Set Metrics

Because each order presents 3 mutually exclusive delivery slots and exactly one is chosen, evaluating performance solely as independent binary rows can be misleading. We evaluate both standard classification metrics and order-level choice ranking quality.

| Metric Type | Metric | Test Model Value | Baseline Value | Interpretation |
| :--- | :--- | :--- | :--- | :--- |
| **Choice Ranking** | **Top-1 Choice Accuracy** | **{choice_metrics['top1_accuracy']:.4f}** | 0.3333 (Random) | Best candidate chosen in **{choice_metrics['top1_accuracy']*100:.1f}%** of orders |
| **Choice Ranking** | **Top-2 Choice Accuracy** | **{choice_metrics['top2_accuracy']:.4f}** | 0.6667 (Random) | Actual chosen slot is in top-2 in **{choice_metrics['top2_accuracy']*100:.1f}%** of orders |
| **Choice Ranking** | **Mean Reciprocal Rank (MRR)** | **{choice_metrics['mean_reciprocal_rank']:.4f}** | 0.6111 (Random) | Average of 1 / rank of the chosen slot |
| **Choice Calibration** | **Choice-Set Log Loss** | **{choice_metrics['choice_set_log_loss']:.4f}** | 1.0986 (Random) | Lower is better; the best possible is {ceiling['choice_set_log_loss']:.4f} |
| **Row Classification** | **PR-AUC (Primary)** | **{pr_auc:.4f}** | {baseline_pr_auc:.4f} (Random) | Lift of +{pr_auc - baseline_pr_auc:.4f} over prior |
| **Row Classification** | **ROC-AUC** | **{roc_auc:.4f}** | 0.5000 (Random) | Chance a chosen slot scores above an unchosen one |
| **Row Calibration** | **Brier Score** | **{brier_score:.4f}** | 0.2222 (Random) | Lower is better |

---

## 2. Baseline Comparison Table

| Approach / Policy | Top-1 Accuracy | Top-2 Accuracy | MRR | Choice Log Loss | Row PR-AUC | Row Brier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Uniform Random Choice** | 0.3333 | 0.6667 | 0.6111 | 1.0986 | {baseline_pr_auc:.4f} | 0.2222 |
| **Always Lowest Price Rule** | {lowest_price_baseline['top1_accuracy']:.4f} | {lowest_price_baseline['top2_accuracy']:.4f} | {lowest_price_baseline['mean_reciprocal_rank']:.4f} | N/A | N/A | N/A |
| **Always Highest Price Rule** | {highest_price_baseline['top1_accuracy']:.4f} | {highest_price_baseline['top2_accuracy']:.4f} | {highest_price_baseline['mean_reciprocal_rank']:.4f} | N/A | N/A | N/A |
{model_rows}
| **Best possible on this data** | {ceiling['top1_accuracy']:.4f} | {ceiling['top2_accuracy']:.4f} | {ceiling['mean_reciprocal_rank']:.4f} | {ceiling['choice_set_log_loss']:.4f} | {ceiling['pr_auc']:.4f} | {ceiling['brier_score']:.4f} |

With {test_orders:,} test orders, the 95% margin on Top-1 is about ±{top1_margin*100:.1f} percentage points, so small gaps between models are not meaningful.

---

## 3. Lead-Time Check

`lead_time_hours` equals 24 + `slot_start_hour` in every row, because simulated orders are placed at midnight for next-day delivery. It is known at checkout, so it is not leakage, but it adds nothing beyond the start hour.

---

## 4. Subgroup and Temporal Stability Audits

To verify that model performance is consistent and does not decay over time or across operational subgroups, we audited test performance across key segments:

"""

    for dim_name, group_list in subgroup_reports.items():
        report_md += f"### {dim_name}\n\n"
        report_md += "| Subgroup | Orders | Offers | Positive Rate | PR-AUC | Brier Score | Top-1 Accuracy | MRR |\n"
        report_md += "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
        for row in group_list:
            top1_str = f"{row['top1_accuracy']:.4f}" if row['top1_accuracy'] is not None else "N/A"
            mrr_str = f"{row['mrr']:.4f}" if row['mrr'] is not None else "N/A"
            report_md += f"| {row['subgroup']} | {row['order_count']:,} | {row['offer_count']:,} | {row['positive_rate']:.4f} | {row['pr_auc']:.4f} | {row['brier_score']:.4f} | {top1_str} | {mrr_str} |\n"
        report_md += "\n"

    report_md += f"""
---

## 5. Probability Calibration Analysis

Within-order choice probabilities $\\hat{{\\pi}}_{{ij}} = \\frac{{\\hat{{p}}_{{ij}}}}{{\\sum_k \\hat{{p}}_{{ik}}}}$ were verified to sum to exactly 1.0000 across all {test_orders:,} test orders.

| Mean Predicted Probability | Observed Fraction of Positives |
| :--- | :--- |
"""
    for pt in calibration_points:
        report_md += f"| {pt['mean_predicted_prob']:.4f} | {pt['fraction_positives']:.4f} |\n"

    report_md += f"""
---

## 6. Top Feature Importances ({importance_method})

> *Disclaimer: Feature importances reflect statistical associations within the semi-synthetic dataset, not causal treatment effects.*

| Rank | Feature | Mean Absolute SHAP Value |
| :--- | :--- | :--- |
"""
    for i, item in enumerate(shap_summary[:10], 1):
        report_md += f"| {i} | `{item['feature']}` | {item['mean_absolute_shap']:.4f} |\n"

    report_md += f"""
---

## 7. How to Read These Results

1. **Guessing scores 33.3%.** Each order has three slots and exactly one is chosen.
2. **The best possible score is known.** The simulator adds random taste to every choice, so even its own formula reaches only {ceiling['top1_accuracy']*100:.1f}% Top-1 on these orders. A model can land slightly above or below that by luck.
3. **The simulator is a logit model.** That favours the conditional logit. On real customer data the ranking of models could differ.
4. **These are simulated choices.** They say nothing about real customers or revenue.
"""


    with open(EVALUATION_REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report_md)
    print(f"Human-readable evaluation report saved to {EVALUATION_REPORT_FILE}")

    return metrics_payload


if __name__ == "__main__":
    evaluate_test_set()
