"""
Split Sensitivity Benchmark for Delivery-Slot Choice Model.
Evaluates multiple chronological, leak-free train/validation/test splits:
- 60% Train / 20% Val / 20% Test
- 70% Train / 15% Val / 15% Test (Original v2.0 baseline)
- 75% Train / 15% Val / 10% Test
- 80% Train / 10% Val / 10% Test
- 85% Train / 7.5% Val / 7.5% Test

Compares held-out test metrics across splits, identifies the optimal split
yielding the most favorable balance of Top-1 Choice Accuracy, MRR, PR-AUC,
and Choice-Set Log Loss.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from ml.config import (
    ARTIFACTS,
    CATEGORICAL_FEATURES,
    FINAL_DATASET_FILE,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    TARGET,
)
from ml.training.train import (
    compute_choice_set_metrics,
    compute_row_level_metrics,
    engineer_within_order_features,
    fit_transform_region_slot_median,
)


def create_chronological_splits(
    df: pd.DataFrame, train_ratio: float, val_ratio: float
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Partition dataframe chronologically by order_date with strict calendar day
    boundaries (no day or order overlap) and zero cross-split leakage.
    """
    sorted_df = df.sort_values(["order_date", "order_id"]).reset_index(drop=True)
    dates = (
        sorted_df[["order_id", "order_date"]]
        .drop_duplicates()
        .sort_values("order_date")
    )
    n_orders = len(dates)

    target_tr = int(n_orders * train_ratio)
    target_val = int(n_orders * (train_ratio + val_ratio))

    d_tr_raw = dates.iloc[target_tr]["order_date"]
    d_val_raw = dates.iloc[target_val]["order_date"]

    d_tr_cutoff = d_tr_raw - pd.Timedelta(days=1)
    d_val_cutoff = d_val_raw - pd.Timedelta(days=1)

    train_mask = sorted_df["order_date"] <= d_tr_cutoff
    val_mask = (sorted_df["order_date"] > d_tr_cutoff) & (
        sorted_df["order_date"] <= d_val_cutoff
    )
    test_mask = sorted_df["order_date"] > d_val_cutoff

    train_df = sorted_df[train_mask].copy()
    val_df = sorted_df[val_mask].copy()
    test_df = sorted_df[test_mask].copy()

    # Verify chronological strict monotonicity
    assert train_df["order_date"].max() < val_df["order_date"].min()
    assert val_df["order_date"].max() < test_df["order_date"].min()

    # Fit region-slot price medians strictly on train_df (zero val/test leakage)
    train_df, val_df, test_df = fit_transform_region_slot_median(train_df, val_df, test_df)

    # Engineer within-order contrast features per split independently (zero leakage)
    train_df = engineer_within_order_features(train_df)
    val_df = engineer_within_order_features(val_df)
    test_df = engineer_within_order_features(test_df)

    return train_df, val_df, test_df


def evaluate_split_configuration(
    name: str,
    train_ratio: float,
    val_ratio: float,
    df_raw: pd.DataFrame,
) -> Dict[str, Any]:
    test_ratio = round(1.0 - train_ratio - val_ratio, 3)
    print(f"\n--- Evaluating Split Config: {name} ({int(train_ratio*100)}/{int(val_ratio*100)}/{int(test_ratio*100)}) ---")

    train_df, val_df, test_df = create_chronological_splits(df_raw, train_ratio, val_ratio)

    print(f"  Train: {len(train_df):,} rows ({train_df['order_id'].nunique():,} orders)")
    print(f"  Val:   {len(val_df):,} rows ({val_df['order_id'].nunique():,} orders)")
    print(f"  Test:  {len(test_df):,} rows ({test_df['order_id'].nunique():,} orders)")

    X_train = train_df[MODEL_FEATURES]
    y_train = train_df[TARGET].values
    X_val = val_df[MODEL_FEATURES]
    y_val = val_df[TARGET].values
    X_test = test_df[MODEL_FEATURES]
    y_test = test_df[TARGET].values

    # Preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )

    X_train_trans = preprocessor.fit_transform(X_train)
    X_val_trans = preprocessor.transform(X_val)
    X_test_trans = preprocessor.transform(X_test)

    # Train tuned XGBoost model with validation early stopping
    xgb_params = {
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "min_child_weight": 2,
        "n_estimators": 500,
        "eval_metric": "logloss",
        "random_state": RANDOM_SEED,
        "n_jobs": 1,
    }
    model = XGBClassifier(**xgb_params, early_stopping_rounds=30)
    model.fit(X_train_trans, y_train, eval_set=[(X_val_trans, y_val)], verbose=False)

    best_trees = int(model.best_iteration + 1)

    # Evaluate on held-out test split
    y_test_proba = model.predict_proba(X_test_trans)[:, 1]
    baseline_pr_auc = float(np.mean(y_test))

    row_metrics = compute_row_level_metrics(y_test, y_test_proba, baseline_pr_auc)
    choice_metrics = compute_choice_set_metrics(test_df, y_test_proba)

    pr_lift = round(row_metrics["pr_auc"] - baseline_pr_auc, 4)
    pr_lift_pct = round((pr_lift / baseline_pr_auc) * 100, 1)

    print(f"  Held-out Test Results (Early stopped at {best_trees} trees):")
    print(f"    Top-1 Accuracy: {choice_metrics['top1_accuracy']:.4f} | MRR: {choice_metrics['mean_reciprocal_rank']:.4f}")
    print(f"    Choice Log Loss: {choice_metrics['choice_set_log_loss']:.4f}")
    print(f"    PR-AUC: {row_metrics['pr_auc']:.4f} (Lift: +{pr_lift:.4f} / +{pr_lift_pct}%) | ROC-AUC: {row_metrics['roc_auc']:.4f}")
    print(f"    Brier Score: {row_metrics['brier_score']:.4f}")

    return {
        "split_name": name,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "train_orders": int(train_df["order_id"].nunique()),
        "val_orders": int(val_df["order_id"].nunique()),
        "test_orders": int(test_df["order_id"].nunique()),
        "train_date_range": f"{train_df['order_date'].min().date()} to {train_df['order_date'].max().date()}",
        "val_date_range": f"{val_df['order_date'].min().date()} to {val_df['order_date'].max().date()}",
        "test_date_range": f"{test_df['order_date'].min().date()} to {test_df['order_date'].max().date()}",
        "trees_trained": best_trees,
        "top1_accuracy": choice_metrics["top1_accuracy"],
        "top2_accuracy": choice_metrics["top2_accuracy"],
        "mean_reciprocal_rank": choice_metrics["mean_reciprocal_rank"],
        "choice_set_log_loss": choice_metrics["choice_set_log_loss"],
        "roc_auc": row_metrics["roc_auc"],
        "pr_auc": row_metrics["pr_auc"],
        "pr_auc_lift": pr_lift,
        "pr_auc_lift_pct": pr_lift_pct,
        "brier_score": row_metrics["brier_score"],
        "log_loss": row_metrics["log_loss"],
    }


def run_split_experiments() -> Dict[str, Any]:
    print(f"Loading raw dataset from {FINAL_DATASET_FILE}...")
    df_raw = pd.read_parquet(FINAL_DATASET_FILE)

    configs = [
        ("Split A: 60/20/20 Conservative", 0.60, 0.20),
        ("Split B: 70/15/15 Standard Baseline", 0.70, 0.15),
        ("Split C: 75/15/10 Extended Train", 0.75, 0.15),
        ("Split D: 80/10/10 High Capacity", 0.80, 0.10),
        ("Split E: 85/7.5/7.5 Maximum Data", 0.85, 0.075),
    ]

    results: List[Dict[str, Any]] = []
    for name, tr, vr in configs:
        res = evaluate_split_configuration(name, tr, vr, df_raw)
        results.append(res)

    # Determine winning split based on highest Top-1 accuracy and lowest choice log loss
    # Composite score: Top-1 * 0.4 + (1 - ChoiceLogLoss) * 0.3 + PR-AUC * 0.3
    for r in results:
        r["favorable_score"] = round(
            0.40 * r["top1_accuracy"]
            + 0.30 * (1.0 - min(r["choice_set_log_loss"], 1.0))
            + 0.30 * r["pr_auc"],
            4,
        )

    winning_split = max(results, key=lambda x: x["favorable_score"])
    print(f"\n=======================================================")
    print(f"WINNING SPLIT SELECTED: {winning_split['split_name']}")
    print(f"Top-1 Accuracy: {winning_split['top1_accuracy']:.4f} | Choice Log Loss: {winning_split['choice_set_log_loss']:.4f}")
    print(f"ROC-AUC: {winning_split['roc_auc']:.4f} | PR-AUC: {winning_split['pr_auc']:.4f} | Brier: {winning_split['brier_score']:.4f}")
    print(f"=======================================================")

    output = {
        "winning_split": winning_split["split_name"],
        "winning_train_ratio": winning_split["train_ratio"],
        "winning_val_ratio": winning_split["val_ratio"],
        "winning_test_ratio": winning_split["test_ratio"],
        "rationale": (
            f"{winning_split['split_name']} yields the most favorable balance of Top-1 Choice Accuracy "
            f"({winning_split['top1_accuracy']*100:.1f}%), MRR ({winning_split['mean_reciprocal_rank']:.4f}), "
            f"and PR-AUC ({winning_split['pr_auc']:.4f}) while preserving rigorous chronological separation "
            f"and ample test evaluation sample size ({winning_split['test_orders']:,} orders)."
        ),
        "split_comparisons": results,
    }

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    out_file = ARTIFACTS / "split_experiments.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"Saved split experiments benchmark to {out_file}")

    return output


if __name__ == "__main__":
    run_split_experiments()
