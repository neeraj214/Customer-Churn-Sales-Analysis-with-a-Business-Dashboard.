"""Helper utilities for data loading, filtering, formatting, and revenue charts."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHURNED_COLOR = "#DC2626"
RETAINED_COLOR = "#2563EB"
MEDIUM_COLOR = "#F59E0B"
LOW_COLOR = "#16A34A"


@st.cache_data
def load_clean_data() -> pd.DataFrame:
    """Load the cleaned Telco Customer Churn dataset."""
    path = PROJECT_ROOT / "data" / "processed" / "telco_clean.csv"
    return pd.read_csv(path)


@st.cache_data
def load_scored_data() -> pd.DataFrame | None:
    """Load precomputed risk-scored customer data if available."""
    path = PROJECT_ROOT / "data" / "processed" / "scored_customers.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_model_metrics() -> dict | None:
    """Load model evaluation metrics JSON if available."""
    path = PROJECT_ROOT / "reports" / "model_metrics.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_churn_model():
    """Load the trained churn prediction model artifact if available."""
    path = PROJECT_ROOT / "models" / "churn_model.pkl"
    if not path.exists():
        return None
    return joblib.load(path)


def format_currency(value: float, decimals: int = 0) -> str:
    """Format a numeric value as USD currency (e.g. $1,234)."""
    return f"${value:,.{decimals}f}"


def format_pct(value: float, decimals: int = 1) -> str:
    """Format a percentage value (e.g. 26.5%)."""
    return f"{value:.{decimals}f}%"


def filter_customer_data(
    df: pd.DataFrame,
    contracts: list[str],
    internet_services: list[str],
    payment_methods: list[str],
    tenure_range: tuple[int, int],
    risk_levels: list[str] | None = None,
) -> pd.DataFrame:
    """Filter customer DataFrame according to sidebar selections."""
    mask = (
        df["Contract"].isin(contracts)
        & df["InternetService"].isin(internet_services)
        & df["PaymentMethod"].isin(payment_methods)
        & df["tenure"].between(tenure_range[0], tenure_range[1])
    )
    if risk_levels is not None and "risk_level" in df.columns:
        mask = mask & df["risk_level"].isin(risk_levels)
    return df.loc[mask].copy()


def plot_revenue_lost_by_contract(df: pd.DataFrame) -> go.Figure:
    """Return a bar chart of monthly recurring revenue lost by Contract type."""
    churned = df[df["Churn"] == 1]
    grouped = (
        churned.groupby("Contract", observed=False)["MonthlyCharges"]
        .sum()
        .reset_index()
        .sort_values("MonthlyCharges", ascending=False)
    )
    grouped["label"] = grouped["MonthlyCharges"].map(lambda v: f"${v:,.0f}")

    fig = px.bar(
        grouped,
        x="Contract",
        y="MonthlyCharges",
        text="label",
        title="Monthly Revenue Lost by Contract Type",
        color_discrete_sequence=[CHURNED_COLOR],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="Contract Type",
        yaxis_title="Monthly Revenue Lost ($)",
        yaxis_range=[0, max(grouped["MonthlyCharges"].max() * 1.18, 100)]
        if not grouped.empty
        else [0, 100],
        template="plotly_white",
    )
    return fig


def plot_clv_by_segment(df: pd.DataFrame) -> go.Figure:
    """Return a bar chart of estimated CLV (ARPU * avg tenure) by Contract type."""
    grouped = (
        df.groupby("Contract", observed=False)
        .agg(arpu=("MonthlyCharges", "mean"), avg_tenure=("tenure", "mean"))
        .reset_index()
    )
    grouped["clv"] = grouped["arpu"] * grouped["avg_tenure"]
    grouped = grouped.sort_values("clv", ascending=False)
    grouped["label"] = grouped["clv"].map(lambda v: f"${v:,.0f}")

    fig = px.bar(
        grouped,
        x="Contract",
        y="clv",
        text="label",
        title="Estimated Customer Lifetime Value (CLV) by Contract",
        color_discrete_sequence=[RETAINED_COLOR],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="Contract Type",
        yaxis_title="Estimated CLV ($)",
        yaxis_range=[0, max(grouped["clv"].max() * 1.18, 100)]
        if not grouped.empty
        else [0, 100],
        template="plotly_white",
    )
    return fig
