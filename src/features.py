"""Feature engineering utilities for the Telco Customer Churn dataset."""

from __future__ import annotations

import pandas as pd


SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

PROTECTION_COLUMNS = [
    "OnlineSecurity",
    "TechSupport",
    "DeviceProtection",
]

TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-72"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific churn features while preserving customerID.

    Added features:
    - ``tenure_group``: Tenure bucket (0-12, 13-24, 25-48, 49-72).
    - ``num_services``: Count of subscribed add-on and core services.
    - ``charges_per_tenure``: TotalCharges / (tenure + 1).
    - ``is_month_to_month``: Binary flag (1 if Contract == "Month-to-month").
    - ``has_autopay``: Binary flag (1 if PaymentMethod is automatic).
    - ``has_protection``: Binary flag (1 if subscribed to any protection service).

    Args:
        df: Cleaned Telco Customer Churn DataFrame.

    Returns:
        DataFrame with engineered features and preserved ``customerID`` (and ``Churn`` if present).
    """
    featured = df.copy()

    # 1. Tenure cohort bucket
    featured["tenure_group"] = pd.cut(
        featured["tenure"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
    ).astype(str)

    # 2. Total number of active services subscribed
    featured["num_services"] = (
        featured[SERVICE_COLUMNS].eq("Yes").sum(axis=1).astype("int64")
    )

    # 3. Average cumulative spend per tenure month (avoid division by zero)
    featured["charges_per_tenure"] = (
        featured["TotalCharges"] / (featured["tenure"] + 1)
    ).astype("float64")

    # 4. Contract flexibility indicator
    featured["is_month_to_month"] = (
        featured["Contract"].eq("Month-to-month").astype("int64")
    )

    # 5. Automatic payment indicator
    featured["has_autopay"] = (
        featured["PaymentMethod"]
        .str.contains("automatic", case=False, na=False)
        .astype("int64")
    )

    # 6. Any protective/support add-on indicator
    featured["has_protection"] = (
        featured[PROTECTION_COLUMNS].eq("Yes").any(axis=1).astype("int64")
    )

    return featured
