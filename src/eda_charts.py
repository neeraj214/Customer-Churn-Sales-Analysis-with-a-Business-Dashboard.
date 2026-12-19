"""Reusable Plotly chart functions for Telco Customer Churn EDA and dashboarding."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.kpis import retention_by_tenure_group

CHURNED_COLOR = "#DC2626"  # Red
RETAINED_COLOR = "#2563EB"  # Blue
STATUS_COLORS = {"Churned": CHURNED_COLOR, "Retained": RETAINED_COLOR}


def _add_status_label(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with a human-readable ChurnStatus column."""
    labeled = df.copy()
    labeled["ChurnStatus"] = labeled["Churn"].map({1: "Churned", 0: "Retained"})
    return labeled


def _plot_churn_rate_bar(
    df: pd.DataFrame,
    group_col: str,
    title: str,
    xaxis_title: str | None = None,
) -> go.Figure:
    """Build a sorted horizontal or vertical bar chart of churn rate (%) by category."""
    summary = (
        df.groupby(group_col, observed=False)["Churn"]
        .agg(churn_rate=lambda s: s.mean() * 100, count="count")
        .reset_index()
        .sort_values("churn_rate", ascending=False)
    )
    summary["churn_rate_label"] = summary["churn_rate"].map(lambda v: f"{v:.1f}%")

    fig = px.bar(
        summary,
        x=group_col,
        y="churn_rate",
        text="churn_rate_label",
        title=title,
        color_discrete_sequence=[CHURNED_COLOR],
        hover_data={"count": True, "churn_rate": ":.2f"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title=xaxis_title or group_col,
        yaxis_title="Churn Rate (%)",
        yaxis_range=[0, max(summary["churn_rate"].max() * 1.18, 10)],
        template="plotly_white",
    )
    return fig


def plot_churn_donut(df: pd.DataFrame) -> go.Figure:
    """Return a donut chart of overall Churned vs Retained customer distribution."""
    labeled = _add_status_label(df)
    counts = labeled["ChurnStatus"].value_counts().reset_index()
    counts.columns = ["ChurnStatus", "Count"]

    fig = px.pie(
        counts,
        names="ChurnStatus",
        values="Count",
        hole=0.55,
        title="Overall Customer Churn Distribution",
        color="ChurnStatus",
        color_discrete_map=STATUS_COLORS,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label+value")
    fig.update_layout(template="plotly_white")
    return fig


def plot_churn_by_contract(df: pd.DataFrame) -> go.Figure:
    """Return a bar chart of churn rate (%) by Contract type."""
    return _plot_churn_rate_bar(
        df,
        group_col="Contract",
        title="Churn Rate by Contract Type",
        xaxis_title="Contract Type",
    )


def plot_churn_by_internet_service(df: pd.DataFrame) -> go.Figure:
    """Return a bar chart of churn rate (%) by InternetService type."""
    return _plot_churn_rate_bar(
        df,
        group_col="InternetService",
        title="Churn Rate by Internet Service",
        xaxis_title="Internet Service",
    )


def plot_churn_by_payment_method(df: pd.DataFrame) -> go.Figure:
    """Return a bar chart of churn rate (%) by PaymentMethod."""
    fig = _plot_churn_rate_bar(
        df,
        group_col="PaymentMethod",
        title="Churn Rate by Payment Method",
        xaxis_title="Payment Method",
    )
    fig.update_xaxes(tickangle=-15)
    return fig


def plot_churn_by_tenure_group(df: pd.DataFrame) -> go.Figure:
    """Return a bar chart of churn rate (%) across tenure cohorts."""
    summary = retention_by_tenure_group(df)
    summary["label"] = summary["churn_rate_pct"].map(lambda v: f"{v:.1f}%")

    fig = px.bar(
        summary,
        x="tenure_group",
        y="churn_rate_pct",
        text="label",
        title="Churn Rate by Tenure Group (Months)",
        color_discrete_sequence=[CHURNED_COLOR],
        hover_data={
            "total_customers": True,
            "churned_customers": True,
            "retention_rate_pct": ":.2f",
        },
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="Tenure Group (Months)",
        yaxis_title="Churn Rate (%)",
        yaxis_range=[0, max(summary["churn_rate_pct"].max() * 1.18, 10)],
        template="plotly_white",
    )
    return fig


def plot_tenure_distribution(df: pd.DataFrame) -> go.Figure:
    """Return an overlaid histogram of customer tenure for Churned vs Retained."""
    labeled = _add_status_label(df)
    fig = px.histogram(
        labeled,
        x="tenure",
        color="ChurnStatus",
        barmode="overlay",
        nbins=36,
        opacity=0.65,
        title="Tenure Distribution: Churned vs Retained",
        color_discrete_map=STATUS_COLORS,
    )
    fig.update_layout(
        xaxis_title="Tenure (Months)",
        yaxis_title="Customer Count",
        legend_title="Status",
        template="plotly_white",
    )
    return fig


def plot_monthly_charges_by_churn(df: pd.DataFrame) -> go.Figure:
    """Return a box plot comparing MonthlyCharges for Churned vs Retained customers."""
    labeled = _add_status_label(df)
    fig = px.box(
        labeled,
        x="ChurnStatus",
        y="MonthlyCharges",
        color="ChurnStatus",
        title="Monthly Charges Distribution by Churn Status",
        color_discrete_map=STATUS_COLORS,
    )
    fig.update_layout(
        xaxis_title="Customer Status",
        yaxis_title="Monthly Charges ($)",
        showlegend=False,
        template="plotly_white",
    )
    return fig


def plot_churn_by_demographics(df: pd.DataFrame) -> go.Figure:
    """Return a grouped subplot bar chart of churn rate (%) by SeniorCitizen, Partner, and Dependents."""
    demo_cols = ["SeniorCitizen", "Partner", "Dependents"]
    fig = make_subplots(rows=1, cols=3, subplot_titles=demo_cols, shared_yaxes=True)

    for idx, col in enumerate(demo_cols, start=1):
        grouped = (
            df.groupby(col, observed=False)["Churn"]
            .mean()
            .mul(100)
            .reset_index()
            .sort_values(col)
        )
        fig.add_trace(
            go.Bar(
                x=grouped[col],
                y=grouped["Churn"],
                text=grouped["Churn"].map(lambda v: f"{v:.1f}%"),
                textposition="outside",
                marker_color=[RETAINED_COLOR, CHURNED_COLOR]
                if len(grouped) == 2
                else CHURNED_COLOR,
                showlegend=False,
            ),
            row=1,
            col=idx,
        )

    fig.update_yaxes(title_text="Churn Rate (%)", range=[0, 55], row=1, col=1)
    fig.update_layout(
        title_text="Churn Rate by Demographic Segments",
        template="plotly_white",
    )
    return fig


def plot_churn_by_addons(df: pd.DataFrame) -> go.Figure:
    """Return a grouped bar chart of churn rate (%) by add-on service adoption (Yes vs No)."""
    addon_cols = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    rows = []
    for col in addon_cols:
        if col not in df.columns:
            continue
        rates = df.groupby(col, observed=False)["Churn"].mean().mul(100)
        for status, rate in rates.items():
            rows.append({"Service": col, "Subscribed": status, "ChurnRate": rate})

    addon_df = pd.DataFrame(rows)
    fig = px.bar(
        addon_df,
        x="Service",
        y="ChurnRate",
        color="Subscribed",
        barmode="group",
        text=addon_df["ChurnRate"].map(lambda v: f"{v:.1f}%"),
        title="Churn Rate by Add-On Service Subscription",
        color_discrete_map={"No": CHURNED_COLOR, "Yes": RETAINED_COLOR},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="Add-On Service",
        yaxis_title="Churn Rate (%)",
        yaxis_range=[0, max(addon_df["ChurnRate"].max() * 1.2, 10)],
        legend_title="Subscribed",
        template="plotly_white",
    )
    return fig


def plot_numeric_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Return a correlation heatmap for numeric features and Churn."""
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    corr = df[numeric_cols].corr().round(2)

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale=[[0.0, RETAINED_COLOR], [0.5, "#FFFFFF"], [1.0, CHURNED_COLOR]],
        zmin=-1,
        zmax=1,
        title="Correlation Heatmap (Numeric Features & Churn)",
    )
    fig.update_layout(template="plotly_white")
    return fig
