"""Pure business KPI functions for the Telco Customer Churn dataset."""

from __future__ import annotations

import pandas as pd


TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-72"]


def churn_rate(df: pd.DataFrame) -> float:
    """Return the proportion of churned customers (0.0 to 1.0)."""
    if df.empty:
        return 0.0
    return float(df["Churn"].mean())


def revenue_lost(df: pd.DataFrame) -> float:
    """Return total monthly recurring revenue lost from churned customers."""
    if df.empty:
        return 0.0
    return float(df.loc[df["Churn"] == 1, "MonthlyCharges"].sum())


def annual_revenue_lost(df: pd.DataFrame) -> float:
    """Return annualized recurring revenue lost (monthly revenue lost * 12)."""
    return float(revenue_lost(df) * 12.0)


def arpu(df: pd.DataFrame) -> float:
    """Return Average Revenue Per User (mean MonthlyCharges)."""
    if df.empty:
        return 0.0
    return float(df["MonthlyCharges"].mean())


def avg_tenure(df: pd.DataFrame) -> float:
    """Return average customer tenure in months."""
    if df.empty:
        return 0.0
    return float(df["tenure"].mean())


def clv(df: pd.DataFrame) -> float:
    """Return estimated Customer Lifetime Value (ARPU * average tenure)."""
    return float(arpu(df) * avg_tenure(df))


def retention_by_tenure_group(df: pd.DataFrame) -> pd.DataFrame:
    """Return retention and churn metrics grouped by tenure bucket.

    Buckets: 0-12, 13-24, 25-48, 49-72 months.
    """
    if df.empty:
        return pd.DataFrame(
            columns=[
                "tenure_group",
                "total_customers",
                "retained_customers",
                "churned_customers",
                "retention_rate_pct",
                "churn_rate_pct",
            ]
        )

    temp = df[["tenure", "Churn"]].copy()
    temp["tenure_group"] = pd.cut(
        temp["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS
    )

    grouped = (
        temp.groupby("tenure_group", observed=False)["Churn"]
        .agg(total_customers="count", churned_customers="sum")
        .reset_index()
    )
    grouped["retained_customers"] = (
        grouped["total_customers"] - grouped["churned_customers"]
    )
    grouped["retention_rate_pct"] = (
        grouped["retained_customers"] / grouped["total_customers"].replace(0, pd.NA) * 100
    ).fillna(0.0).round(2)
    grouped["churn_rate_pct"] = (
        grouped["churned_customers"] / grouped["total_customers"].replace(0, pd.NA) * 100
    ).fillna(0.0).round(2)
    grouped["tenure_group"] = grouped["tenure_group"].astype(str)

    return grouped[
        [
            "tenure_group",
            "total_customers",
            "retained_customers",
            "churned_customers",
            "retention_rate_pct",
            "churn_rate_pct",
        ]
    ]


def customers_at_risk(df: pd.DataFrame) -> int:
    """Return count of active customers on Month-to-month contracts with tenure <= 12."""
    if df.empty:
        return 0
    mask = (
        (df["Churn"] == 0)
        & (df["Contract"] == "Month-to-month")
        & (df["tenure"] <= 12)
    )
    return int(mask.sum())


def compute_kpi_summary(df: pd.DataFrame) -> dict:
    """Compute a JSON-serializable dictionary of all core business KPIs."""
    retention_df = retention_by_tenure_group(df)
    return {
        "total_customers": int(len(df)),
        "churned_customers": int((df["Churn"] == 1).sum()) if not df.empty else 0,
        "retained_customers": int((df["Churn"] == 0).sum()) if not df.empty else 0,
        "churn_rate_pct": round(churn_rate(df) * 100, 2),
        "monthly_revenue_lost": round(revenue_lost(df), 2),
        "annual_revenue_lost": round(annual_revenue_lost(df), 2),
        "arpu": round(arpu(df), 2),
        "avg_tenure_months": round(avg_tenure(df), 2),
        "clv": round(clv(df), 2),
        "customers_at_risk": customers_at_risk(df),
        "retention_by_tenure_group": retention_df.to_dict(orient="records"),
    }
