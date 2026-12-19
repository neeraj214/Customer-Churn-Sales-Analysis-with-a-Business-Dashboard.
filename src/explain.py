"""SHAP global explainability utilities for the trained churn model."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression


def compute_shap_values(
    pipeline,
    X_sample: pd.DataFrame,
) -> tuple[shap.Explanation | np.ndarray, pd.DataFrame]:
    """Compute SHAP values for a fitted preprocessing + classifier pipeline.

    Args:
        pipeline: Fitted sklearn/imblearn Pipeline containing ``preprocessor`` and ``model``.
        X_sample: Feature DataFrame (raw engineered features before preprocessing).

    Returns:
        Tuple of ``(shap_values_for_positive_class, transformed_feature_df)``.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    X_trans = preprocessor.transform(X_sample)
    feature_names = preprocessor.get_feature_names_out()
    X_trans_df = pd.DataFrame(X_trans, columns=feature_names, index=X_sample.index)

    if isinstance(model, LogisticRegression):
        explainer = shap.LinearExplainer(model, X_trans_df)
        shap_vals = explainer.shap_values(X_trans_df)
    else:
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_trans_df)
        # RandomForest returns a list [class_0, class_1] or 3D array (n, p, 2)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]

    return shap_vals, X_trans_df


def generate_shap_plots(
    pipeline,
    X_sample: pd.DataFrame,
    output_dir: Path,
    max_display: int = 15,
) -> tuple[Path, Path, pd.DataFrame]:
    """Generate and save SHAP beeswarm summary and mean |SHAP| bar plots.

    Args:
        pipeline: Fitted Pipeline containing ``preprocessor`` and ``model``.
        X_sample: Feature DataFrame to explain.
        output_dir: Directory where ``shap_summary.png`` and ``shap_bar.png`` are saved.
        max_display: Number of top features to display.

    Returns:
        Tuple of ``(summary_path, bar_path, top_features_df)``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    shap_vals, X_trans_df = compute_shap_values(pipeline, X_sample)

    summary_path = output_dir / "shap_summary.png"
    bar_path = output_dir / "shap_bar.png"

    # 1. Global SHAP beeswarm summary plot
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_vals,
        X_trans_df,
        max_display=max_display,
        show=False,
    )
    plt.title(f"SHAP Global Summary (Top {max_display} Features)", fontsize=13)
    plt.tight_layout()
    plt.savefig(summary_path, dpi=200, bbox_inches="tight")
    plt.close()

    # 2. Mean |SHAP| bar chart
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_vals,
        X_trans_df,
        plot_type="bar",
        max_display=max_display,
        show=False,
    )
    plt.title(f"Mean |SHAP| Feature Importance (Top {max_display})", fontsize=13)
    plt.tight_layout()
    plt.savefig(bar_path, dpi=200, bbox_inches="tight")
    plt.close()

    # Return ranked importance DataFrame for reporting
    mean_abs = np.abs(shap_vals).mean(axis=0)
    importance_df = (
        pd.DataFrame(
            {"feature": X_trans_df.columns, "mean_abs_shap": mean_abs}
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    return summary_path, bar_path, importance_df
