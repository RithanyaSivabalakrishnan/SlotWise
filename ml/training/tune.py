"""
Tune XGBoost with Optuna.

Every trial is scored by its mean choice-set log loss over expanding time windows
inside the training split. The validation and test splits are never used here.
The number of trees is tuned like any other setting, so no early stopping is needed
and no fold's scoring data influences its own training.
"""

import json
from typing import Any, Dict

import numpy as np
import optuna

from ml.config import MODEL_FEATURES, RANDOM_SEED, TUNING_FILE
from ml.features.choice_set import choice_probabilities
from ml.training.train import (
    chronological_folds,
    fit_model,
    load_and_verify_data,
    order_log_losses,
    score_model,
)

N_TRIALS = 50


def suggest_params(trial: optuna.Trial) -> Dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 600, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 7),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 30, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.001, 5, log=True),
    }


def tune(n_trials: int = N_TRIALS) -> Dict[str, Any]:
    train_df, _, _ = load_and_verify_data()
    folds = list(chronological_folds(train_df))

    def objective(trial: optuna.Trial) -> float:
        params = {**suggest_params(trial), "random_state": RANDOM_SEED, "n_jobs": -1}
        scores, losses = [], []
        for fold_train, fold_val in folds:
            pipeline = fit_model("xgboost_tuned", fold_train, params)
            probabilities = choice_probabilities(pipeline, fold_val, MODEL_FEATURES)
            scores.append(score_model(fold_val, probabilities))
            losses.append(order_log_losses(fold_val, probabilities).mean())
        trial.set_user_attr("scores", {
            metric: float(np.mean([s[metric] for s in scores])) for metric in scores[0]
        })
        return float(np.mean(losses))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED)
    )
    study.optimize(objective, n_trials=n_trials)

    def rounded(params: Dict[str, Any]) -> Dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in params.items()}

    trials = []
    for trial in study.trials:
        params = rounded(trial.params)
        scores = trial.user_attrs["scores"]
        trials.append({
            "candidate_id": trial.number + 1,
            **params,
            "best_trees": params["n_estimators"],
            "val_log_loss": round(trial.value, 5),
            "val_pr_auc": round(scores["pr_auc"], 4),
            "val_top1_accuracy": round(scores["top1_accuracy"], 4),
            "val_mrr": round(scores["mean_reciprocal_rank"], 4),
            "status": "Winning Configuration" if trial.number == study.best_trial.number else "Evaluated",
        })

    result = {
        "title": "XGBoost tuning with Optuna (TPE sampler)",
        "objective": "Minimise mean choice-set log loss over 5 expanding time windows",
        "validation_split": "Folds inside the training split; validation and test splits not used",
        "n_trials": len(trials),
        "trials": trials,
        "optimal_parameters": rounded(study.best_params),
    }
    with open(TUNING_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Best of {len(trials)} trials: log loss {study.best_value:.5f}")
    print(f"Settings: {result['optimal_parameters']}")
    return result


if __name__ == "__main__":
    tune()
