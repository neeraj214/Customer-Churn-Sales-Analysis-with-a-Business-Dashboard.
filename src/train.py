"""Model training, cross-validation, hyperparameter tuning, and threshold optimization."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# Ensure project root is importable when invoked as `python src/train.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_features
from src.preprocessing import ID_COL, TARGET_COL, build_preprocessor, get_feature_columns

RANDOM_STATE = 42


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute Recall, Precision, F1, and ROC-AUC at a given probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def tune_threshold(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> tuple[float, dict[str, float]]:
    """Select the decision threshold in [0.30, 0.60] that maximizes F1 score."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.30, 0.61, 0.05), 2)

    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics: dict[str, float] = {}

    for thresh in thresholds:
        metrics = evaluate_predictions(y_true, y_prob, threshold=float(thresh))
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_threshold = float(thresh)
            best_metrics = metrics

    return best_threshold, best_metrics


def get_param_distributions(model_name: str) -> dict:
    """Return hyperparameter search space for RandomizedSearchCV based on model name."""
    if "Logistic Regression" in model_name:
        return {
            "model__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
            "model__solver": ["lbfgs", "liblinear"],
        }
    if "Random Forest" in model_name:
        return {
            "model__n_estimators": [150, 250, 350, 500],
            "model__max_depth": [5, 8, 12, 16, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4, 8],
        }
    # XGBoost or XGBoost + SMOTE
    return {
        "model__n_estimators": [100, 150, 200, 300],
        "model__max_depth": [3, 4, 5, 6],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "model__min_child_weight": [1, 3, 5, 7],
    }


def train_and_evaluate(
    data_path: Path | None = None,
    model_out_path: Path | None = None,
    metrics_out_path: Path | None = None,
) -> dict:
    """Run the full training, CV, tuning, and evaluation pipeline.

    Args:
        data_path: Path to cleaned CSV (defaults to ``data/processed/telco_clean.csv``).
        model_out_path: Output path for best model pickle (defaults to ``models/churn_model.pkl``).
        metrics_out_path: Output path for metrics JSON (defaults to ``reports/model_metrics.json``).

    Returns:
        Dictionary containing model comparison results, best model info, and test metrics.
    """
    data_path = data_path or (PROJECT_ROOT / "data" / "processed" / "telco_clean.csv")
    model_out_path = model_out_path or (PROJECT_ROOT / "models" / "churn_model.pkl")
    metrics_out_path = metrics_out_path or (PROJECT_ROOT / "reports" / "model_metrics.json")

    model_out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load cleaned data & engineer features
    raw_df = pd.read_csv(data_path)
    feat_df = build_features(raw_df)

    X = feat_df.drop(columns=[c for c in [ID_COL, TARGET_COL] if c in feat_df.columns])
    y = feat_df[TARGET_COL]

    numeric_cols, categorical_cols = get_feature_columns(feat_df)

    # 2. Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = round(neg_count / pos_count, 4)

    # 3. Define candidate pipelines
    candidates: dict[str, Pipeline | ImbPipeline] = {
        "Logistic Regression": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.05,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "XGBoost + SMOTE": ImbPipeline(
            [
                ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.05,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    comparison_rows: list[dict] = []
    fitted_models: dict[str, Pipeline | ImbPipeline] = {}

    for name, pipe in candidates.items():
        cv_auc = float(
            cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()
        )
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        y_prob = pipe.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_predictions(y_test, y_prob, threshold=0.5)
        comparison_rows.append(
            {
                "model": name,
                "cv_roc_auc": round(cv_auc, 4),
                **test_metrics,
            }
        )

    # 4. Select best baseline model by 5-fold CV ROC-AUC and tune with RandomizedSearchCV
    best_baseline_row = max(comparison_rows, key=lambda r: r["cv_roc_auc"])
    best_base_name = best_baseline_row["model"]
    best_base_pipe = candidates[best_base_name]

    search = RandomizedSearchCV(
        estimator=best_base_pipe,
        param_distributions=get_param_distributions(best_base_name),
        n_iter=20,
        scoring="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    tuned_pipe = search.best_estimator_

    # 5. Tune decision threshold (0.30 to 0.60) using out-of-fold training probabilities (no test leakage)
    oof_probs = cross_val_predict(
        tuned_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    best_threshold, _ = tune_threshold(y_train, oof_probs)

    tuned_test_probs = tuned_pipe.predict_proba(X_test)[:, 1]
    tuned_test_metrics = evaluate_predictions(
        y_test, tuned_test_probs, threshold=best_threshold
    )

    tuned_name = f"{best_base_name} (Tuned @ {best_threshold:.2f})"
    comparison_rows.append(
        {
            "model": tuned_name,
            "cv_roc_auc": round(
                float(
                    cross_val_score(
                        tuned_pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
                    ).mean()
                ),
                4,
            ),
            **tuned_test_metrics,
        }
    )

    # 6. Save best pipeline & metrics
    joblib.dump(
        {
            "pipeline": tuned_pipe,
            "threshold": best_threshold,
            "model_name": tuned_name,
            "feature_columns": X.columns.tolist(),
        },
        model_out_path,
    )

    metrics_payload = {
        "best_model": tuned_name,
        "base_model": best_base_name,
        "best_threshold": best_threshold,
        "best_params": search.best_params_,
        "scale_pos_weight": scale_pos_weight,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "models": comparison_rows,
    }
    with open(metrics_out_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


def main() -> None:
    """CLI entrypoint for training and printing the model comparison table."""
    results = train_and_evaluate()
    df_results = pd.DataFrame(results["models"])[
        ["model", "recall", "precision", "f1", "roc_auc", "cv_roc_auc"]
    ]
    print("=== Model Comparison (Test Set + 5-Fold CV ROC-AUC) ===")
    print(df_results.to_string(index=False))
    print(f"\nBest model saved to: models/churn_model.pkl ({results['best_model']})")
    print(f"Best threshold: {results['best_threshold']}")
    print("Metrics saved to: reports/model_metrics.json")


if __name__ == "__main__":
    main()
