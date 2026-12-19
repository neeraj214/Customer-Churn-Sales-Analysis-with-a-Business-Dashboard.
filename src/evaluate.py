"""Plotly evaluation visualizations for churn classification models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def plot_confusion_matrix(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    title: str = "Confusion Matrix (Best Model)",
) -> go.Figure:
    """Return a Plotly heatmap of the binary confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    labels = ["Retained (0)", "Churned (1)"]

    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        title=title,
    )
    fig.update_layout(
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        coloraxis_showscale=False,
        template="plotly_white",
    )
    return fig


def plot_roc_curves(
    model_probs: dict[str, tuple[pd.Series | np.ndarray, np.ndarray]],
    title: str = "ROC Curves Across Candidate Models",
) -> go.Figure:
    """Return a Plotly figure comparing ROC curves for all models on one chart."""
    fig = go.Figure()

    for model_name, (y_true, y_prob) in model_probs.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = roc_auc_score(y_true, y_prob)
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{model_name} (AUC = {auc_val:.3f})",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(dash="dash", color="gray"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate (Recall)",
        template="plotly_white",
        legend=dict(x=0.55, y=0.05),
    )
    return fig


def plot_precision_recall_curves(
    model_probs: dict[str, tuple[pd.Series | np.ndarray, np.ndarray]],
    title: str = "Precision-Recall Curves Across Candidate Models",
) -> go.Figure:
    """Return a Plotly figure comparing Precision-Recall curves for all models."""
    fig = go.Figure()

    for model_name, (y_true, y_prob) in model_probs.items():
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap_val = average_precision_score(y_true, y_prob)
        fig.add_trace(
            go.Scatter(
                x=recall,
                y=precision,
                mode="lines",
                name=f"{model_name} (AP = {ap_val:.3f})",
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Recall",
        yaxis_title="Precision",
        template="plotly_white",
        legend=dict(x=0.05, y=0.05),
    )
    return fig


def plot_model_comparison(
    metrics_df: pd.DataFrame,
    title: str = "Model Performance Comparison (Test Set)",
) -> go.Figure:
    """Return a grouped bar chart comparing Recall, Precision, F1, and ROC-AUC."""
    metric_cols = ["recall", "precision", "f1", "roc_auc"]
    melted = metrics_df.melt(
        id_vars="model",
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].str.upper().str.replace("_", "-")

    fig = px.bar(
        melted,
        x="model",
        y="Score",
        color="Metric",
        barmode="group",
        text=melted["Score"].map(lambda v: f"{v:.3f}"),
        title=title,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="Model",
        yaxis_title="Score",
        yaxis_range=[0, 1.12],
        template="plotly_white",
    )
    return fig
