"""
Train reproducible delivery-slot choice models using leak-free chronological splits.
Evaluates both row-level metrics and order-choice-set ranking metrics.
Compares Random Choice, Lowest Price rule, Highest Price rule, Logistic Regression baseline,
and Tuned XGBoost with validation-based early stopping.

v2.0: Adds within-order contrast features (price_vs_order_mean, price_rank_in_order,
      hour_vs_order_max_hour, is_latest_slot_in_order, is_earliest_slot_in_order,
      norm_price_in_order) that encode relative slot attractiveness — crucial for
      discrete choice modelling.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from ml.config import (
    ARTIFACTS,
    CATEGORICAL_FEATURES,
    FINAL_DATASET_FILE,
    FORBIDDEN_MODEL_FEATURES,
    MODEL_FEATURES,
    MODEL_METADATA_FILE,
    MODEL_PIPELINE_FILE,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    TARGET,
    WITHIN_ORDER_FEATURES,
)


def fit_transform_region_slot_median(
    train_df: pd.DataFrame, *other_dfs: pd.DataFrame
) -> Tuple[pd.DataFrame, ...]:
    """
    Fit (customer_region, slot_start_hour) -> median(slot_price) strictly on train_df
    and recompute price_vs_region_slot_median on train_df and any evaluation/test splits.
    Falls back to the global training median if a (region, hour) pair is unseen in train_df.
    """
    train_medians = train_df.groupby(
        ["customer_region", "slot_start_hour"]
    )["slot_price"].median()
    global_median = float(train_df["slot_price"].median())

    transformed = []
    for part in (train_df, *other_dfs):
        out = part.copy()
        idx = pd.MultiIndex.from_frame(out[["customer_region", "slot_start_hour"]])
        mapped = train_medians.reindex(idx).to_numpy(dtype=float)
        mapped = np.where(np.isnan(mapped), global_median, mapped)
        out["price_vs_region_slot_median"] = np.round(
            out["slot_price"].to_numpy(dtype=float) - mapped, 2
        )
        transformed.append(out)

    return tuple(transformed)


def build_lr_pipeline() -> Pipeline:
    """Build reproducible Logistic Regression preprocessing + classifier pipeline."""
    lr_preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", lr_preprocessor),
            ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_SEED, solver="lbfgs")),
        ]
    )


def build_xgb_preprocessor() -> ColumnTransformer:
    """Build reproducible XGBoost ColumnTransformer (OHE categoricals, passthrough numerics)."""
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def build_xgb_pipeline(xgb_params: Dict[str, Any]) -> Pipeline:
    """Build full end-to-end XGBoost preprocessing + classifier pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_xgb_preprocessor()),
            ("classifier", XGBClassifier(**xgb_params)),
        ]
    )


def engineer_within_order_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute within-order contrast features for each candidate slot.
    These features encode the *relative* attractiveness of a slot compared
    to its siblings in the same choice set — essential for a discrete choice model.

    IMPORTANT: Must be applied per-split independently to avoid cross-split leakage.
    At inference time, all 3 candidate slots for an order must be passed together
    to compute these group statistics.
    """
    df = df.copy()

    grp_price = df.groupby("order_id")["slot_price"]
    order_mean_price = grp_price.transform("mean")
    order_min_price = grp_price.transform("min")
    order_max_price = grp_price.transform("max")
    price_range = (order_max_price - order_min_price).clip(lower=1e-6)

    df["price_vs_order_mean"] = (df["slot_price"] - order_mean_price).round(4)
    df["price_rank_in_order"] = grp_price.rank(ascending=True, method="first")
    df["norm_price_in_order"] = ((df["slot_price"] - order_min_price) / price_range).round(4)

    grp_hour = df.groupby("order_id")["slot_start_hour"]
    order_max_hour = grp_hour.transform("max")
    order_min_hour = grp_hour.transform("min")

    df["hour_vs_order_max_hour"] = (df["slot_start_hour"] - order_max_hour).astype(float)
    df["is_latest_slot_in_order"] = (df["slot_start_hour"] == order_max_hour).astype(float)
    df["is_earliest_slot_in_order"] = (df["slot_start_hour"] == order_min_hour).astype(float)

    return df


def load_and_verify_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load final Parquet dataset, verify chronological splits and zero leakage,
    then fit train-only transformations (region-slot median & within-order contrasts).
    """
    print(f"Loading final dataset from {FINAL_DATASET_FILE}...")
    df = pd.read_parquet(FINAL_DATASET_FILE)

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found in dataset.")

    target_values = set(df[TARGET].unique())
    if not target_values.issubset({0, 1}):
        raise ValueError(f"Target has non-binary values: {target_values}")

    # Check splits
    splits = set(df["split"].unique())
    expected_splits = {"train", "validation", "test"}
    if not expected_splits.issubset(splits):
        raise ValueError(f"Missing required splits. Found: {splits}")

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "validation"].copy()
    test_df = df[df["split"] == "test"].copy()

    # Verify orders do not overlap across splits
    train_orders = set(train_df["order_id"])
    val_orders = set(val_df["order_id"])
    test_orders = set(test_df["order_id"])

    if (train_orders & val_orders) or (val_orders & test_orders) or (train_orders & test_orders):
        raise ValueError("Order leakage detected across train/validation/test splits!")

    # Verify date boundaries do not overlap
    train_max_date = train_df["order_date"].max()
    val_min_date = val_df["order_date"].min()
    val_max_date = val_df["order_date"].max()
    test_min_date = test_df["order_date"].min()

    if train_max_date >= val_min_date or val_max_date >= test_min_date:
        raise ValueError("Chronological split dates overlap!")

    # Recompute price_vs_region_slot_median strictly from training split medians (zero val/test leakage)
    print("Fitting region-slot price medians on training split only (leak-free)...")
    train_df, val_df, test_df = fit_transform_region_slot_median(train_df, val_df, test_df)

    # Engineer within-order features per split (leak-free: no cross-split group stats)
    print("Engineering within-order contrast features (per-split, leak-free)...")
    train_df = engineer_within_order_features(train_df)
    val_df = engineer_within_order_features(val_df)
    test_df = engineer_within_order_features(test_df)

    # Check forbidden features are excluded from MODEL_FEATURES
    forbidden_in_features = set(MODEL_FEATURES) & set(FORBIDDEN_MODEL_FEATURES)
    if forbidden_in_features:
        raise ValueError(
            f"Target leakage! Forbidden columns in MODEL_FEATURES: {forbidden_in_features}"
        )

    # Verify all MODEL_FEATURES are now present
    for s_df in (train_df, val_df, test_df):
        missing = [f for f in MODEL_FEATURES if f not in s_df.columns]
        if missing:
            raise ValueError(f"Missing engineered features in DataFrame: {missing}")

    # Verify every order has exactly 3 candidates and exactly 1 selected
    for s_name, s_df in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
        order_sizes = s_df.groupby("order_id").size()
        if not (order_sizes == 3).all():
            raise ValueError(f"{s_name} contains orders without exactly 3 candidates!")
        sel_counts = s_df.groupby("order_id")[TARGET].sum()
        if not (sel_counts == 1).all():
            raise ValueError(f"{s_name} contains orders without exactly 1 selected slot!")

    print(
        f"Data verified cleanly:\n"
        f"  Train:      {len(train_df):,} rows ({train_df['order_id'].nunique():,} orders), {train_df['order_date'].min().date()} to {train_max_date.date()}\n"
        f"  Validation: {len(val_df):,} rows ({val_df['order_id'].nunique():,} orders), {val_min_date.date()} to {val_max_date.date()}\n"
        f"  Test:       {len(test_df):,} rows ({test_df['order_id'].nunique():,} orders), {test_min_date.date()} to {test_df['order_date'].max().date()}"
    )

    return train_df, val_df, test_df


def compute_choice_set_metrics(df: pd.DataFrame, scores: np.ndarray) -> Dict[str, float]:
    """
    Compute order-level choice metrics: Top-1 accuracy, Top-2 accuracy, MRR,
    and Choice-Set Log Loss using normalized within-order choice probabilities.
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


def compute_rule_choice_metrics(df: pd.DataFrame, rank_ascending_col: str) -> Dict[str, float]:
    """Compute choice metrics for deterministic ranking policies (e.g., lowest price)."""
    eval_df = df[["order_id", TARGET, rank_ascending_col]].copy()
    eval_df["rank"] = eval_df.groupby("order_id")[rank_ascending_col].rank(
        ascending=True, method="first"
    )
    selected = eval_df[eval_df[TARGET] == 1]
    top1 = float((selected["rank"] == 1).mean())
    top2 = float((selected["rank"] <= 2).mean())
    mrr = float((1.0 / selected["rank"]).mean())
    return {
        "top1_accuracy": round(top1, 4),
        "top2_accuracy": round(top2, 4),
        "mean_reciprocal_rank": round(mrr, 4),
    }


def compute_row_level_metrics(
    y_true: np.ndarray, y_proba: np.ndarray, baseline_pr_auc: float
) -> Dict[str, float]:
    """Compute binary classification row-level metrics."""
    clipped_proba = np.clip(y_proba, 1e-15, 1.0 - 1e-15)
    return {
        "pr_auc": float(round(average_precision_score(y_true, y_proba), 4)),
        "baseline_pr_auc": float(round(baseline_pr_auc, 4)),
        "roc_auc": float(round(roc_auc_score(y_true, y_proba), 4)),
        "brier_score": float(round(brier_score_loss(y_true, y_proba), 4)),
        "log_loss": float(round(log_loss(y_true, clipped_proba), 4)),
    }


def run_chronological_group_cv(
    raw_train_df: pd.DataFrame,
    xgb_params: Dict[str, Any],
    n_splits: int = 5,
) -> Dict[str, Any]:
    """
    Perform leak-free expanding-window Chronological Group Cross-Validation
    strictly within the training split (never touching validation or test splits).

    Within every fold:
    1. Unique orders are partitioned by calendar day boundaries (zero order overlap,
       strictly monotonic dates: max(fold_train.order_date) < min(fold_val.order_date)).
    2. price_vs_region_slot_median is fitted strictly on fold_train and applied to fold_val.
    3. Within-order contrast features are engineered independently per fold.
    4. Full sklearn Pipelines (ColumnTransformer + classifier) are fitted only on fold_train.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    order_dates = (
        raw_train_df[["order_id", "order_date"]]
        .drop_duplicates()
        .sort_values(["order_date", "order_id"])
        .reset_index(drop=True)
    )
    unique_dates = np.sort(order_dates["order_date"].unique())
    n_blocks = n_splits + 1
    date_blocks = np.array_split(unique_dates, n_blocks)

    folds_summary: List[Dict[str, Any]] = []
    lr_fold_metrics: List[Dict[str, float]] = []
    xgb_fold_metrics: List[Dict[str, float]] = []
    cal_fold_metrics: List[Dict[str, float]] = []

    print(f"\n6. Running {n_splits}-fold expanding-window Chronological Group CV (train split only)...")
    for fold_idx in range(1, n_splits + 1):
        train_cutoff_date = pd.Timestamp(date_blocks[fold_idx - 1][-1])
        val_start_date = pd.Timestamp(date_blocks[fold_idx][0])
        val_end_date = pd.Timestamp(date_blocks[fold_idx][-1])

        fold_train_raw = raw_train_df[raw_train_df["order_date"] <= train_cutoff_date].copy()
        fold_val_raw = raw_train_df[
            (raw_train_df["order_date"] >= val_start_date)
            & (raw_train_df["order_date"] <= val_end_date)
        ].copy()

        if fold_train_raw["order_date"].max() >= fold_val_raw["order_date"].min():
            raise ValueError(f"CV Fold {fold_idx} chronological boundary violation!")
        if set(fold_train_raw["order_id"]) & set(fold_val_raw["order_id"]):
            raise ValueError(f"CV Fold {fold_idx} order_id overlap detected!")

        # Leak-free per-fold transformations
        fold_train, fold_val = fit_transform_region_slot_median(fold_train_raw, fold_val_raw)
        fold_train = engineer_within_order_features(fold_train)
        fold_val = engineer_within_order_features(fold_val)

        X_f_tr = fold_train[MODEL_FEATURES]
        y_f_tr = fold_train[TARGET].values
        X_f_va = fold_val[MODEL_FEATURES]
        y_f_va = fold_val[TARGET].values
        f_baseline_pr = float(np.mean(y_f_va))

        # Pipeline 1: Logistic Regression
        lr_pipe = build_lr_pipeline()
        lr_pipe.fit(X_f_tr, y_f_tr)
        lr_probs = lr_pipe.predict_proba(X_f_va)[:, 1]
        lr_m = {**compute_row_level_metrics(y_f_va, lr_probs, f_baseline_pr), **compute_choice_set_metrics(fold_val, lr_probs)}
        lr_fold_metrics.append(lr_m)

        # Pipeline 2: Tuned XGBoost
        xgb_pipe = build_xgb_pipeline(xgb_params)
        xgb_pipe.fit(X_f_tr, y_f_tr)
        xgb_probs = xgb_pipe.predict_proba(X_f_va)[:, 1]
        xgb_m = {**compute_row_level_metrics(y_f_va, xgb_probs, f_baseline_pr), **compute_choice_set_metrics(fold_val, xgb_probs)}
        xgb_fold_metrics.append(xgb_m)

        # Pipeline 3: Sigmoid-Calibrated XGBoost (calibrated strictly inside fold_train via StratifiedGroupKFold)
        inner_cv = list(StratifiedGroupKFold(n_splits=3).split(X_f_tr, y_f_tr, groups=fold_train["order_id"]))
        cal_pipe = Pipeline(
            steps=[
                ("preprocessor", build_xgb_preprocessor()),
                ("classifier", CalibratedClassifierCV(XGBClassifier(**xgb_params), method="sigmoid", cv=inner_cv)),
            ]
        )
        cal_pipe.fit(X_f_tr, y_f_tr)
        cal_probs = cal_pipe.predict_proba(X_f_va)[:, 1]
        cal_m = {**compute_row_level_metrics(y_f_va, cal_probs, f_baseline_pr), **compute_choice_set_metrics(fold_val, cal_probs)}
        cal_fold_metrics.append(cal_m)

        folds_summary.append({
            "fold": fold_idx,
            "train_orders": int(fold_train["order_id"].nunique()),
            "val_orders": int(fold_val["order_id"].nunique()),
            "train_date_range": f"{fold_train['order_date'].min().date()} to {fold_train['order_date'].max().date()}",
            "val_date_range": f"{fold_val['order_date'].min().date()} to {fold_val['order_date'].max().date()}",
            "logistic_regression": lr_m,
            "xgboost_tuned": xgb_m,
            "xgboost_calibrated": cal_m,
        })
        print(
            f"   Fold {fold_idx} ({fold_val['order_id'].nunique():,} val orders): "
            f"XGB Top-1={xgb_m['top1_accuracy']:.4f}, PR-AUC={xgb_m['pr_auc']:.4f}, ChoiceLoss={xgb_m['choice_set_log_loss']:.4f} | "
            f"LR Top-1={lr_m['top1_accuracy']:.4f}, ChoiceLoss={lr_m['choice_set_log_loss']:.4f}"
        )

    def _aggregate(records: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        keys = ["top1_accuracy", "top2_accuracy", "mean_reciprocal_rank", "choice_set_log_loss", "pr_auc", "roc_auc", "brier_score", "log_loss"]
        agg = {}
        for k in keys:
            vals = [r[k] for r in records]
            agg[k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
            }
        return agg

    cv_summary = {
        "strategy": f"{n_splits}-Fold Expanding-Window Chronological Group CV (order_id grouped, train split only)",
        "n_splits": n_splits,
        "leakage_guarantees": [
            "Strict calendar-day cutoff between fold_train and fold_val",
            "Zero order_id overlap across folds",
            "price_vs_region_slot_median fitted strictly on fold_train",
            "Within-order contrast features computed independently per fold",
            "ColumnTransformer preprocessing fitted strictly inside each fold pipeline",
        ],
        "aggregate_metrics": {
            "logistic_regression": _aggregate(lr_fold_metrics),
            "xgboost_tuned": _aggregate(xgb_fold_metrics),
            "xgboost_calibrated": _aggregate(cal_fold_metrics),
        },
        "folds": folds_summary,
    }

    xgb_agg = cv_summary["aggregate_metrics"]["xgboost_tuned"]
    lr_agg = cv_summary["aggregate_metrics"]["logistic_regression"]
    cal_agg = cv_summary["aggregate_metrics"]["xgboost_calibrated"]
    print(
        f"   CV Summary (XGBoost):  Top-1={xgb_agg['top1_accuracy']['mean']:.4f}±{xgb_agg['top1_accuracy']['std']:.4f}, "
        f"PR-AUC={xgb_agg['pr_auc']['mean']:.4f}±{xgb_agg['pr_auc']['std']:.4f}, "
        f"ChoiceLoss={xgb_agg['choice_set_log_loss']['mean']:.4f}±{xgb_agg['choice_set_log_loss']['std']:.4f}"
    )
    print(
        f"   CV Summary (LogReg):   Top-1={lr_agg['top1_accuracy']['mean']:.4f}±{lr_agg['top1_accuracy']['std']:.4f}, "
        f"PR-AUC={lr_agg['pr_auc']['mean']:.4f}±{lr_agg['pr_auc']['std']:.4f}, "
        f"ChoiceLoss={lr_agg['choice_set_log_loss']['mean']:.4f}±{lr_agg['choice_set_log_loss']['std']:.4f}"
    )
    print(
        f"   CV Summary (Cal-XGB):  Top-1={cal_agg['top1_accuracy']['mean']:.4f}±{cal_agg['top1_accuracy']['std']:.4f}, "
        f"PR-AUC={cal_agg['pr_auc']['mean']:.4f}±{cal_agg['pr_auc']['std']:.4f}, "
        f"ChoiceLoss={cal_agg['choice_set_log_loss']['mean']:.4f}±{cal_agg['choice_set_log_loss']['std']:.4f}"
    )
    return cv_summary


def train_models() -> Dict[str, Any]:
    """Train baseline models and tuned XGBoost, validate via chronological CV & validation split, and save winning artifact."""
    raw_df = pd.read_parquet(FINAL_DATASET_FILE)
    raw_train_df = raw_df[raw_df["split"] == "train"].copy()

    train_df, val_df, test_df = load_and_verify_data()

    X_train = train_df[MODEL_FEATURES]
    y_train = train_df[TARGET].values
    X_val = val_df[MODEL_FEATURES]
    y_val = val_df[TARGET].values

    val_baseline_pr_auc = float(np.mean(y_val))

    print("\n" + "=" * 65)
    print("MODEL CANDIDATES & BASELINES (VALIDATION SPLIT AUDIT)")
    print("=" * 65)

    # 1. Uniform Random Baseline
    random_row_metrics = {
        "pr_auc": val_baseline_pr_auc,
        "baseline_pr_auc": val_baseline_pr_auc,
        "roc_auc": 0.5000,
        "brier_score": 0.2222,
        "log_loss": 0.6365,
    }
    random_choice_metrics = {
        "top1_accuracy": 0.3333,
        "top2_accuracy": 0.6667,
        "mean_reciprocal_rank": 0.6111,
        "choice_set_log_loss": round(float(-np.log(1 / 3)), 4),
    }
    print(f"\n1. Uniform Random Baseline:")
    print(f"   Top-1 Accuracy: {random_choice_metrics['top1_accuracy']:.4f} | MRR: {random_choice_metrics['mean_reciprocal_rank']:.4f} | Choice Log Loss: {random_choice_metrics['choice_set_log_loss']:.4f}")

    # 2. Lowest Price Rule Baseline
    lowest_price_choice = compute_rule_choice_metrics(val_df, "slot_price")
    print(f"\n2. Always-Lowest-Price Rule Baseline:")
    print(f"   Top-1 Accuracy: {lowest_price_choice['top1_accuracy']:.4f} | MRR: {lowest_price_choice['mean_reciprocal_rank']:.4f}")

    # 3. Highest Price Rule Baseline
    val_df["neg_price"] = -val_df["slot_price"]
    highest_price_choice = compute_rule_choice_metrics(val_df, "neg_price")
    print(f"\n3. Always-Highest-Price Rule Baseline:")
    print(f"   Top-1 Accuracy: {highest_price_choice['top1_accuracy']:.4f} | MRR: {highest_price_choice['mean_reciprocal_rank']:.4f}")

    # 4. Logistic Regression Baseline
    print("\n4. Training Logistic Regression baseline...")
    lr_pipeline = build_lr_pipeline()
    lr_pipeline.fit(X_train, y_train)
    lr_val_proba = lr_pipeline.predict_proba(X_val)[:, 1]
    lr_row = compute_row_level_metrics(y_val, lr_val_proba, val_baseline_pr_auc)
    lr_choice = compute_choice_set_metrics(val_df, lr_val_proba)
    print(f"   Row PR-AUC:     {lr_row['pr_auc']:.4f} | ROC-AUC: {lr_row['roc_auc']:.4f} | Brier: {lr_row['brier_score']:.4f}")
    print(f"   Top-1 Accuracy: {lr_choice['top1_accuracy']:.4f} | MRR: {lr_choice['mean_reciprocal_rank']:.4f} | Choice Log Loss: {lr_choice['choice_set_log_loss']:.4f}")

    # 5. Tuned XGBoost Candidate Model (with validation early stopping)
    print("\n5. Training Tuned XGBoost candidate models (expanded search)...")
    xgb_preprocessor = build_xgb_preprocessor()

    X_train_trans = xgb_preprocessor.fit_transform(X_train)
    X_val_trans = xgb_preprocessor.transform(X_val)

    # Expanded systematic hyperparameter search on validation split
    # Optimized for choice-set ranking (deeper trees, lower LR, more trees)
    candidate_configs = [
        # Original configs
        {"max_depth": 4, "learning_rate": 0.08, "subsample": 0.90, "colsample_bytree": 0.85, "min_child_weight": 2},
        {"max_depth": 5, "learning_rate": 0.04, "subsample": 0.85, "colsample_bytree": 0.85, "min_child_weight": 2},
        {"max_depth": 6, "learning_rate": 0.04, "subsample": 0.85, "colsample_bytree": 0.80, "min_child_weight": 3},
        # New configs — deeper trees capture feature interactions better (peak*price, etc.)
        {"max_depth": 6, "learning_rate": 0.05, "subsample": 0.80, "colsample_bytree": 0.75, "min_child_weight": 2, "gamma": 0.1},
        {"max_depth": 7, "learning_rate": 0.03, "subsample": 0.80, "colsample_bytree": 0.70, "min_child_weight": 3, "gamma": 0.1},
        {"max_depth": 5, "learning_rate": 0.06, "subsample": 0.85, "colsample_bytree": 0.80, "min_child_weight": 2, "reg_alpha": 0.1, "reg_lambda": 1.5},
        {"max_depth": 6, "learning_rate": 0.03, "subsample": 0.90, "colsample_bytree": 0.80, "min_child_weight": 2, "reg_alpha": 0.05, "reg_lambda": 1.0},
        {"max_depth": 8, "learning_rate": 0.02, "subsample": 0.75, "colsample_bytree": 0.70, "min_child_weight": 3, "gamma": 0.2},
    ]

    best_xgb_params = None
    best_val_loss = float("inf")
    best_n_trees = 100
    tuning_trials = []

    print("   Searching hyperparameter candidates on validation split...")
    for idx, cfg in enumerate(candidate_configs, 1):
        test_params = dict(cfg)
        test_params.update({
            "n_estimators": 600,
            "eval_metric": "logloss",
            "random_state": RANDOM_SEED,
            "n_jobs": 1,
        })
        clf = XGBClassifier(**test_params, early_stopping_rounds=40)
        clf.fit(X_train_trans, y_train, eval_set=[(X_val_trans, y_val)], verbose=False)
        trees = int(clf.best_iteration + 1)

        val_probs = clf.predict_proba(X_val_trans)[:, 1]
        loss = log_loss(y_val, np.clip(val_probs, 1e-15, 1.0 - 1e-15))
        pr = average_precision_score(y_val, val_probs)
        choice = compute_choice_set_metrics(val_df, val_probs)
        print(f"   Candidate {idx} (depth={cfg['max_depth']}, lr={cfg['learning_rate']}, trees={trees}): Val LogLoss={loss:.4f}, PR-AUC={pr:.4f}, Top-1={choice['top1_accuracy']:.4f}")

        trial_record = {
            "candidate_id": idx,
            "max_depth": cfg["max_depth"],
            "learning_rate": cfg["learning_rate"],
            "subsample": cfg["subsample"],
            "colsample_bytree": cfg["colsample_bytree"],
            "min_child_weight": cfg["min_child_weight"],
            "reg_alpha": cfg.get("reg_alpha", 0.0),
            "reg_lambda": cfg.get("reg_lambda", 1.0),
            "gamma": cfg.get("gamma", 0.0),
            "best_trees": trees,
            "val_log_loss": round(float(loss), 4),
            "val_pr_auc": round(float(pr), 4),
            "val_top1_accuracy": round(float(choice["top1_accuracy"]), 4),
            "val_mrr": round(float(choice["mean_reciprocal_rank"]), 4),
            "status": "Evaluated",
        }
        tuning_trials.append(trial_record)

        if loss < best_val_loss:
            best_val_loss = loss
            best_xgb_params = dict(cfg)
            best_n_trees = trees

    # Mark winning trial
    for trial in tuning_trials:
        if trial["val_log_loss"] == round(float(best_val_loss), 4):
            trial["status"] = "Winning Optimal Configuration"

    # Save hyperparameter tuning artifact
    hp_artifact_file = ARTIFACTS / "hyperparameter_tuning.json"
    with open(hp_artifact_file, "w", encoding="utf-8") as f:
        json.dump({
            "title": "Hyperparameter Optimization Trials Log",
            "objective": "Minimize Validation Log-Loss and Maximize Choice Top-1 Accuracy",
            "validation_split": f"Chronological Validation Split ({len(val_df):,} offers across {val_df['order_id'].nunique():,} orders)",
            "trials": tuning_trials,
            "optimal_parameters": {
                **best_xgb_params,
                "n_estimators": best_n_trees,
            },
        }, f, indent=2)

    best_xgb_params.update({
        "eval_metric": "logloss",
        "random_state": RANDOM_SEED,
        "n_jobs": 1,
    })
    print(f"   Selected optimal config: depth={best_xgb_params['max_depth']}, lr={best_xgb_params['learning_rate']}, trees={best_n_trees}")

    final_params = dict(best_xgb_params)
    final_params["n_estimators"] = best_n_trees
    final_pipeline = build_xgb_pipeline(final_params)
    final_pipeline.fit(X_train, y_train)

    xgb_val_proba = final_pipeline.predict_proba(X_val)[:, 1]
    xgb_row = compute_row_level_metrics(y_val, xgb_val_proba, val_baseline_pr_auc)
    xgb_choice = compute_choice_set_metrics(val_df, xgb_val_proba)
    print(f"   Row PR-AUC:     {xgb_row['pr_auc']:.4f} | ROC-AUC: {xgb_row['roc_auc']:.4f} | Brier: {xgb_row['brier_score']:.4f}")
    print(f"   Top-1 Accuracy: {xgb_choice['top1_accuracy']:.4f} | MRR: {xgb_choice['mean_reciprocal_rank']:.4f} | Choice Log Loss: {xgb_choice['choice_set_log_loss']:.4f}")

    # 6. Pipeline-based Chronological Group Cross-Validation (leak-free on train split)
    cv_summary = run_chronological_group_cv(raw_train_df, final_params, n_splits=5)

    # 7. Out-of-sample Probability Calibration check (fitted strictly on train_df via StratifiedGroupKFold)
    print("\n7. Checking probability calibration (fitted strictly on train_df, evaluated on val_df)...")
    from sklearn.model_selection import StratifiedGroupKFold
    cal_inner_cv = list(StratifiedGroupKFold(n_splits=3).split(X_train, y_train, groups=train_df["order_id"]))
    calibrated_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_xgb_preprocessor()),
            ("classifier", CalibratedClassifierCV(XGBClassifier(**final_params), method="sigmoid", cv=cal_inner_cv)),
        ]
    )
    calibrated_pipeline.fit(X_train, y_train)
    cal_val_proba = calibrated_pipeline.predict_proba(X_val)[:, 1]
    cal_row = compute_row_level_metrics(y_val, cal_val_proba, val_baseline_pr_auc)
    cal_choice = compute_choice_set_metrics(val_df, cal_val_proba)
    print(f"   Calibrated PR-AUC: {cal_row['pr_auc']:.4f} | Brier: {cal_row['brier_score']:.4f} | Top-1: {cal_choice['top1_accuracy']:.4f} | Choice Log Loss: {cal_choice['choice_set_log_loss']:.4f}")

    # Select model: If calibrated model has better choice loss, select it; else final_pipeline
    if cal_choice["choice_set_log_loss"] < xgb_choice["choice_set_log_loss"]:
        selected_pipeline = calibrated_pipeline
        winning_name = "Calibrated Tuned XGBoost v2 (Sigmoid)"
        is_calibrated = True
        winning_row = cal_row
        winning_choice = cal_choice
    else:
        selected_pipeline = final_pipeline
        winning_name = "Tuned XGBoost v2 (Early Stopped, Within-Order Features)"
        is_calibrated = False
        winning_row = xgb_row
        winning_choice = xgb_choice

    print(f"\nWinning Model Selected: {winning_name}")
    print(f"Validation Choice Top-1 Accuracy: {winning_choice['top1_accuracy']:.4f}")
    print(f"Validation Choice-Set Log Loss:  {winning_choice['choice_set_log_loss']:.4f}")

    # Save inference artifact
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_pipeline, MODEL_PIPELINE_FILE)
    print(f"\nInference pipeline successfully saved to {MODEL_PIPELINE_FILE}")

    # Save model metadata
    model_metadata = {
        "model_version": "xgb-v2.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "winning_model": winning_name,
        "is_calibrated": is_calibrated,
        "target": TARGET,
        "feature_count": len(MODEL_FEATURES),
        "features": MODEL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "within_order_features": WITHIN_ORDER_FEATURES,
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "cross_validation": cv_summary,
        "validation_comparison": {
            "uniform_random": {**random_row_metrics, **random_choice_metrics},
            "lowest_price_rule": lowest_price_choice,
            "highest_price_rule": highest_price_choice,
            "logistic_regression": {**lr_row, **lr_choice},
            "xgboost_tuned": {**xgb_row, **xgb_choice},
            "xgboost_calibrated": {**cal_row, **cal_choice},
        },
        "xgb_hyperparameters": {
            **best_xgb_params,
            "n_estimators": best_n_trees,
        },
        "engineering_notes": (
            "v2.0 adds 6 within-order contrast features: price_vs_order_mean, price_rank_in_order, "
            "norm_price_in_order, hour_vs_order_max_hour, is_latest_slot_in_order, "
            "is_earliest_slot_in_order. Pipeline fits region-slot price medians strictly on train "
            "and validates robustness via 5-fold expanding-window chronological group CV."
        ),
        "limitations_caveat": (
            "Model is trained on semi-synthetic slot-choice data. Predicted probabilities "
            "measure agreement with simulated utility functions, not real customer checkout behavior."
        ),
    }

    with open(MODEL_METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(model_metadata, f, indent=2)
    print(f"Model metadata successfully saved to {MODEL_METADATA_FILE}")

    return model_metadata


if __name__ == "__main__":
    train_models()
