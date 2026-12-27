"""
Train the delivery-slot choice models on leak-free chronological splits.

Compares conditional logit, logistic regression and tuned XGBoost with expanding-window
cross-validation inside the training split, then keeps the simplest model that is not
measurably worse than the best one. The test split is never used here.

Run ml.training.tune first: it finds the XGBoost settings used in the comparison.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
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
    CONDITIONAL_LOGIT_FEATURES,
    FINAL_DATASET_FILE,
    FORBIDDEN_MODEL_FEATURES,
    MODEL_FEATURES,
    MODEL_METADATA_FILE,
    MODEL_PIPELINE_FILE,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    REGION_MEDIANS_FILE,
    TARGET,
    TUNING_FILE,
    WITHIN_ORDER_FEATURES,
)
from ml.features.choice_set import (
    apply_region_slot_medians,
    choice_probabilities,
    engineer_within_order_features,
    fit_region_slot_medians,
)
from ml.training.conditional_logit import ConditionalLogit

# Simplest first. The selection rule prefers earlier entries when scores are tied.
MODELS_BY_SIMPLICITY = ["conditional_logit", "logistic_regression", "xgboost_tuned"]
MODEL_LABELS = {
    "conditional_logit": "Conditional Logit",
    "logistic_regression": "Logistic Regression",
    "xgboost_tuned": "Tuned XGBoost",
}


def fit_transform_region_slot_median(
    train_df: pd.DataFrame, *other_dfs: pd.DataFrame
) -> Tuple[pd.DataFrame, ...]:
    """
    Fit (customer_region, slot_start_hour) -> median(slot_price) strictly on train_df
    and recompute price_vs_region_slot_median on train_df and any evaluation/test splits.
    Falls back to the global training median if a (region, hour) pair is unseen in train_df.
    """
    medians = fit_region_slot_medians(train_df)
    return tuple(apply_region_slot_medians(part, medians) for part in (train_df, *other_dfs))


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


def build_conditional_logit_pipeline() -> Pipeline:
    """Standardise the slot-level features, then fit a conditional logit."""
    return Pipeline(
        steps=[
            (
                "preprocessor",
                ColumnTransformer([("num", StandardScaler(), CONDITIONAL_LOGIT_FEATURES)]),
            ),
            ("classifier", ConditionalLogit()),
        ]
    )


def fit_model(name: str, df: pd.DataFrame, xgb_params: Dict[str, Any]) -> Pipeline:
    """Fit one of MODELS_BY_SIMPLICITY on an engineered DataFrame."""
    if name == "conditional_logit":
        pipeline = build_conditional_logit_pipeline()
        return pipeline.fit(
            df[MODEL_FEATURES], df[TARGET].values, classifier__groups=df["order_id"].values
        )
    pipeline = build_lr_pipeline() if name == "logistic_regression" else build_xgb_pipeline(xgb_params)
    return pipeline.fit(df[MODEL_FEATURES], df[TARGET].values)


def load_xgb_params() -> Dict[str, Any]:
    """Read the settings found by ml.training.tune."""
    if not TUNING_FILE.exists():
        raise FileNotFoundError("Run 'python -m ml.training.tune' before training.")
    with open(TUNING_FILE, "r", encoding="utf-8") as f:
        params = json.load(f)["optimal_parameters"]
    return {**params, "eval_metric": "logloss", "random_state": RANDOM_SEED, "n_jobs": 1}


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


def order_log_losses(df: pd.DataFrame, probabilities: np.ndarray) -> pd.Series:
    """Choice-set log loss of each order: -log(probability given to the chosen slot)."""
    chosen = df[TARGET].values == 1
    losses = -np.log(np.clip(probabilities[chosen], 1e-15, 1.0))
    return pd.Series(losses, index=df.loc[chosen, "order_id"].values).sort_index()


def score_model(df: pd.DataFrame, probabilities: np.ndarray) -> Dict[str, float]:
    """Row-level and choice-set metrics from within-order probabilities."""
    y_true = df[TARGET].values
    return {
        **compute_row_level_metrics(y_true, probabilities, float(np.mean(y_true))),
        **compute_choice_set_metrics(df, probabilities),
    }


def chronological_folds(
    raw_train_df: pd.DataFrame, n_splits: int = 5
) -> Iterator[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Yield (train, validation) pairs where training always comes before validation.

    The training window grows with each fold. Orders never cross folds, and price
    medians are learned again from each fold's own training part.
    """
    unique_dates = np.sort(raw_train_df["order_date"].unique())
    blocks = np.array_split(unique_dates, n_splits + 1)
    for i in range(1, n_splits + 1):
        fold_train = raw_train_df[raw_train_df["order_date"] <= blocks[i - 1][-1]]
        fold_val = raw_train_df[raw_train_df["order_date"].isin(blocks[i])]
        if set(fold_train["order_id"]) & set(fold_val["order_id"]):
            raise ValueError(f"CV fold {i}: the same order is in both parts.")
        fold_train, fold_val = fit_transform_region_slot_median(fold_train, fold_val)
        yield engineer_within_order_features(fold_train), engineer_within_order_features(fold_val)


def paired_bootstrap_interval(
    differences: np.ndarray, n_resamples: int = 1000
) -> Tuple[float, float]:
    """95% interval for the mean of per-order differences, resampling whole orders."""
    rng = np.random.default_rng(RANDOM_SEED)
    n = len(differences)
    means = [differences[rng.integers(0, n, n)].mean() for _ in range(n_resamples)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def select_model(losses: Dict[str, np.ndarray]) -> Tuple[str, Dict[str, Any]]:
    """
    Pick the simplest model that is not measurably worse than the best one.

    A model is measurably worse when the whole 95% interval of its extra loss,
    compared with the lowest-loss model on the same orders, is above zero.
    """
    best = min(losses, key=lambda name: losses[name].mean())
    comparison = {}
    for name in MODELS_BY_SIMPLICITY:
        extra = losses[name] - losses[best]
        low, high = paired_bootstrap_interval(extra)
        comparison[name] = {
            "mean_log_loss": round(float(losses[name].mean()), 5),
            "extra_loss_vs_best": round(float(extra.mean()), 5),
            "extra_loss_95_interval": [round(low, 5), round(high, 5)],
            "measurably_worse_than_best": bool(low > 0),
        }
    selected = next(
        name for name in MODELS_BY_SIMPLICITY if not comparison[name]["measurably_worse_than_best"]
    )
    return selected, {
        "rule": "Simplest model whose extra log loss versus the best has a 95% interval touching zero",
        "lowest_loss_model": best,
        "selected_model": selected,
        "comparison": comparison,
    }


def run_chronological_group_cv(
    raw_train_df: pd.DataFrame, xgb_params: Dict[str, Any], n_splits: int = 5
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Score every model on the same folds. Returns a summary and per-order losses."""
    folds, losses = [], {name: [] for name in MODELS_BY_SIMPLICITY}
    for i, (fold_train, fold_val) in enumerate(chronological_folds(raw_train_df, n_splits), 1):
        record: Dict[str, Any] = {
            "fold": i,
            "train_orders": int(fold_train["order_id"].nunique()),
            "val_orders": int(fold_val["order_id"].nunique()),
            "train_date_range": f"{fold_train['order_date'].min().date()} to {fold_train['order_date'].max().date()}",
            "val_date_range": f"{fold_val['order_date'].min().date()} to {fold_val['order_date'].max().date()}",
        }
        for name in MODELS_BY_SIMPLICITY:
            pipeline = fit_model(name, fold_train, xgb_params)
            probabilities = choice_probabilities(pipeline, fold_val, MODEL_FEATURES)
            record[name] = score_model(fold_val, probabilities)
            losses[name].append(order_log_losses(fold_val, probabilities).to_numpy())
        folds.append(record)
        print(f"   Fold {i}: " + " | ".join(
            f"{name} {record[name]['choice_set_log_loss']:.4f}" for name in MODELS_BY_SIMPLICITY
        ))

    metric_names = list(folds[0][MODELS_BY_SIMPLICITY[0]])
    summary = {
        "strategy": f"{n_splits}-fold expanding-window chronological CV, grouped by order, training split only",
        "n_splits": n_splits,
        "aggregate_metrics": {
            name: {
                metric: {
                    "mean": round(float(np.mean([f[name][metric] for f in folds])), 4),
                    "std": round(float(np.std([f[name][metric] for f in folds], ddof=1)), 4),
                }
                for metric in metric_names
            }
            for name in MODELS_BY_SIMPLICITY
        },
        "folds": folds,
    }
    return summary, {name: np.concatenate(parts) for name, parts in losses.items()}


def train_models() -> Dict[str, Any]:
    """Compare the models, keep one, and save it with its metadata."""
    train_df, val_df, test_df = load_and_verify_data()
    xgb_params = load_xgb_params()

    print("\nCross-validated choice-set log loss (lower is better, guessing = 1.0986):")
    cv_summary, cv_losses = run_chronological_group_cv(train_df, xgb_params)
    selected, selection = select_model(cv_losses)
    for name, row in selection["comparison"].items():
        print(f"   {name}: {row['mean_log_loss']:.5f}, extra vs best {row['extra_loss_vs_best']:+.5f} {row['extra_loss_95_interval']}")
    print(f"Selected: {MODEL_LABELS[selected]}")

    # The validation split took no part in tuning or selection, so it is a fair second check.
    validation = {
        "uniform_random": {"top1_accuracy": 0.3333, "choice_set_log_loss": round(float(np.log(3)), 4)},
        "lowest_price_rule": compute_rule_choice_metrics(val_df, "slot_price"),
        "highest_price_rule": compute_rule_choice_metrics(
            val_df.assign(neg_price=-val_df["slot_price"]), "neg_price"
        ),
    }
    pipelines = {}
    for name in MODELS_BY_SIMPLICITY:
        pipelines[name] = fit_model(name, train_df, xgb_params)
        validation[name] = score_model(
            val_df, choice_probabilities(pipelines[name], val_df, MODEL_FEATURES)
        )
        print(f"   Validation {name}: log loss {validation[name]['choice_set_log_loss']:.4f}, Top-1 {validation[name]['top1_accuracy']:.4f}")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipelines[selected], MODEL_PIPELINE_FILE)

    # The API needs the same training medians to rebuild price_vs_region_slot_median.
    with open(REGION_MEDIANS_FILE, "w", encoding="utf-8") as f:
        json.dump(fit_region_slot_medians(train_df), f, indent=2)

    model_metadata = {
        "model_version": f"{selected.replace('_', '-')}-v3.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "selected_model": selected,
        "winning_model": MODEL_LABELS[selected],
        "is_calibrated": False,
        "target": TARGET,
        "feature_count": len(MODEL_FEATURES),
        "features": MODEL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "within_order_features": WITHIN_ORDER_FEATURES,
        "conditional_logit_features": CONDITIONAL_LOGIT_FEATURES,
        "conditional_logit_coefficients_per_std": {
            feature: round(float(value), 4)
            for feature, value in zip(
                CONDITIONAL_LOGIT_FEATURES,
                pipelines["conditional_logit"].named_steps["classifier"].coef_,
            )
        },
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "model_selection": selection,
        "cross_validation": cv_summary,
        "validation_comparison": validation,
        "xgb_hyperparameters": xgb_params,
        "limitations_caveat": (
            "Model is trained on semi-synthetic slot-choice data. The simulator is itself a logit "
            "choice model, which favours the conditional logit. Results measure agreement with "
            "simulated preferences, not real customer behaviour."
        ),
    }
    with open(MODEL_METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(model_metadata, f, indent=2)
    print(f"Saved {MODEL_LABELS[selected]} to {MODEL_PIPELINE_FILE}")
    return model_metadata


if __name__ == "__main__":
    train_models()
