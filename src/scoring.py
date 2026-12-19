"""Customer churn risk scoring and plain-language SHAP reason extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import build_features

ID_COL = "customerID"
TARGET_COL = "Churn"

HIGH_RISK_THRESHOLD = 0.60
MEDIUM_RISK_THRESHOLD = 0.30

# Plain-language mapping for common encoded feature names
FEATURE_LABELS: dict[str, str] = {
    "Contract_Month-to-month": "Month-to-month contract",
    "is_month_to_month": "Month-to-month contract",
    "Contract_One year": "One-year contract",
    "Contract_Two year": "Two-year contract",
    "tenure": "Short customer tenure",
    "tenure_group_0-12": "First-year customer (0-12 mo)",
    "InternetService_Fiber optic": "Fiber optic internet plan",
    "InternetService_DSL": "DSL internet plan",
    "PaymentMethod_Electronic check": "Electronic check payment",
    "has_autopay": "No automatic payment",
    "MonthlyCharges": "High monthly charges",
    "TotalCharges": "Cumulative spend",
    "charges_per_tenure": "High spend per tenure month",
    "OnlineSecurity_No": "No Online Security add-on",
    "TechSupport_No": "No Tech Support add-on",
    "DeviceProtection_No": "No Device Protection add-on",
    "has_protection": "No protection add-ons",
    "PaperlessBilling_Yes": "Paperless billing",
    "SeniorCitizen_Yes": "Senior citizen segment",
    "Partner_No": "No partner on account",
    "Dependents_No": "No dependents on account",
    "num_services": "Number of subscribed services",
}


def _unwrap_pipeline(model):
    """Extract the sklearn/imblearn Pipeline from a saved model dict or return as-is."""
    if isinstance(model, dict) and "pipeline" in model:
        return model["pipeline"]
    return model


def _humanize_feature_name(raw_name: str) -> str:
    """Convert an encoded feature name into a business-friendly reason."""
    if raw_name in FEATURE_LABELS:
        return FEATURE_LABELS[raw_name]
    return raw_name.replace("_", " ")


def score_customers(df: pd.DataFrame, model) -> pd.DataFrame:
    """Score customers with predicted churn probabilities.

    Args:
        df: Cleaned Telco Customer Churn DataFrame.
        model: Fitted pipeline or artifact dictionary containing ``pipeline``.

    Returns:
        Copy of ``df`` with an added ``churn_probability`` column.
    """
    pipeline = _unwrap_pipeline(model)
    featured = build_features(df)
    X = featured.drop(columns=[c for c in [ID_COL, TARGET_COL] if c in featured.columns])

    scored = df.copy()
    scored["churn_probability"] = pipeline.predict_proba(X)[:, 1].round(4)
    return scored


def assign_risk_level(prob: float) -> str:
    """Categorize churn probability into High (>=0.60), Medium (0.30-0.59), or Low (<0.30)."""
    if prob >= HIGH_RISK_THRESHOLD:
        return "High"
    if prob >= MEDIUM_RISK_THRESHOLD:
        return "Medium"
    return "Low"


def expected_revenue_at_risk(df: pd.DataFrame) -> pd.Series:
    """Compute monthly expected revenue at risk (churn_probability * MonthlyCharges) for active customers."""
    is_active = (df["Churn"] == 0) if "Churn" in df.columns else True
    risk_rev = np.where(
        is_active,
        df["churn_probability"] * df["MonthlyCharges"],
        0.0,
    )
    return pd.Series(risk_rev, index=df.index, dtype="float64").round(2)


def explain_top_risk_factors_batch(
    df: pd.DataFrame,
    model,
    top_n: int = 3,
) -> list[str]:
    """Compute top N plain-language SHAP churn drivers for each row in ``df``."""
    from src.explain import compute_shap_values

    pipeline = _unwrap_pipeline(model)
    featured = build_features(df)
    X = featured.drop(columns=[c for c in [ID_COL, TARGET_COL] if c in featured.columns])

    shap_vals, X_trans_df = compute_shap_values(pipeline, X)
    feature_names = X_trans_df.columns.tolist()

    reasons_list: list[str] = []
    for row_idx in range(len(X_trans_df)):
        row_shap = shap_vals[row_idx]
        # Prefer positive SHAP values (factors pushing toward churn); fallback to |SHAP|
        pos_indices = np.where(row_shap > 0)[0]
        if len(pos_indices) >= top_n:
            ranked = pos_indices[np.argsort(row_shap[pos_indices])[::-1][:top_n]]
        else:
            ranked = np.argsort(np.abs(row_shap))[::-1][:top_n]

        top_labels = [_humanize_feature_name(feature_names[i]) for i in ranked]
        reasons_list.append("; ".join(top_labels))

    return reasons_list


def top_risk_factors(df_row: pd.DataFrame | pd.Series, model) -> list[str]:
    """Return the top 3 plain-language SHAP churn drivers for a single customer.

    Args:
        df_row: Single-row DataFrame or Series representing one customer.
        model: Fitted pipeline or artifact dictionary containing ``pipeline``.

    Returns:
        List of up to 3 human-readable risk factor strings.
    """
    row_df = df_row.to_frame().T if isinstance(df_row, pd.Series) else df_row.iloc[:1]
    reasons_str = explain_top_risk_factors_batch(row_df, model, top_n=3)[0]
    return [r.strip() for r in reasons_str.split(";") if r.strip()]
