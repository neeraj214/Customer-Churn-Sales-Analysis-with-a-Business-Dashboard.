"""Data cleaning utilities for the Telco Customer Churn dataset."""

from __future__ import annotations

import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize the raw Telco Customer Churn DataFrame.

    Steps performed:
    1. Strip leading/trailing whitespace from column names and string values.
    2. Drop duplicate rows.
    3. Convert ``TotalCharges`` to numeric and fill NaN with 0.0 where ``tenure == 0``.
    4. Convert ``SeniorCitizen`` (0/1) to ``"No"``/``"Yes"`` for categorical consistency.
    5. Replace ``"No internet service"`` and ``"No phone service"`` with ``"No"``.
    6. Map target column ``Churn`` from ``"Yes"``/``"No"`` to ``1``/``0``.
    7. Enforce expected numeric and integer data types.

    Args:
        df: Raw Telco Customer Churn DataFrame.

    Returns:
        Cleaned DataFrame ready for EDA and downstream feature engineering.
    """
    cleaned = df.copy()

    # 1. Strip whitespace from column names and string/object columns
    cleaned.columns = cleaned.columns.str.strip()
    str_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        cleaned[col] = cleaned[col].str.strip()

    # 2. Remove exact duplicate records after whitespace normalization
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # 3. Convert TotalCharges to numeric (blank strings become NaN)
    # Customers with tenure == 0 have not been billed yet, so their TotalCharges is 0.0
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned.loc[cleaned["tenure"] == 0, "TotalCharges"] = (
        cleaned.loc[cleaned["tenure"] == 0, "TotalCharges"].fillna(0.0)
    )

    # 4. Standardize SeniorCitizen to Yes/No to match other demographic flags
    if pd.api.types.is_numeric_dtype(cleaned["SeniorCitizen"]):
        cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].map({1: "Yes", 0: "No"})

    # 5. Consolidate redundant service-absence categories into "No"
    cleaned = cleaned.replace(
        {
            "No internet service": "No",
            "No phone service": "No",
        }
    )

    # 6. Encode target variable Churn as binary 1/0
    if cleaned["Churn"].dtype == "object" or pd.api.types.is_string_dtype(cleaned["Churn"]):
        cleaned["Churn"] = cleaned["Churn"].map({"Yes": 1, "No": 0})

    # 7. Fix numeric data types
    cleaned["tenure"] = cleaned["tenure"].astype("int64")
    cleaned["MonthlyCharges"] = cleaned["MonthlyCharges"].astype("float64")
    cleaned["TotalCharges"] = cleaned["TotalCharges"].astype("float64")
    cleaned["Churn"] = cleaned["Churn"].astype("int64")

    return cleaned
