"""Preprocessing transformers for the Telco Customer Churn ML pipeline."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ID_COL = "customerID"
TARGET_COL = "Churn"


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Identify numeric and categorical feature columns, excluding ID and target.

    Args:
        df: Feature-engineered DataFrame.

    Returns:
        Tuple of ``(numeric_cols, categorical_cols)``.
    """
    excluded = {ID_COL, TARGET_COL}
    feature_df = df.drop(columns=[c for c in excluded if c in df.columns])

    numeric_cols = feature_df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = feature_df.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    return numeric_cols, categorical_cols


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for numeric scaling and one-hot encoding.

    Args:
        numeric_cols: List of numeric column names to standardize.
        categorical_cols: List of categorical column names to one-hot encode.

    Returns:
        Configured ``ColumnTransformer`` instance.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor
