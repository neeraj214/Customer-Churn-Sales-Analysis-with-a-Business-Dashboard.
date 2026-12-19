"""Streamlit Business Dashboard for Customer Churn & Sales Analysis."""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.utils import (
    CHURNED_COLOR,
    LOW_COLOR,
    MEDIUM_COLOR,
    filter_customer_data,
    format_currency,
    format_pct,
    load_churn_model,
    load_clean_data,
    load_model_metrics,
    load_scored_data,
    plot_clv_by_segment,
    plot_revenue_lost_by_contract,
)
from src.eda_charts import (
    plot_churn_by_contract,
    plot_churn_by_internet_service,
    plot_churn_by_payment_method,
    plot_churn_by_tenure_group,
    plot_monthly_charges_by_churn,
)
from src.features import build_features
from src.kpis import (
    annual_revenue_lost,
    arpu,
    churn_rate,
    customers_at_risk,
    revenue_lost,
)
from src.scoring import (
    ID_COL,
    TARGET_COL,
    assign_risk_level,
    expected_revenue_at_risk,
    top_risk_factors,
)

st.set_page_config(
    page_title="Customer Churn & Sales Dashboard",
    page_icon="📊",
    layout="wide",
)


def _style_risk_level(val: str) -> str:
    """Apply consistent color styling to risk_level cells."""
    if val == "High":
        return f"color: {CHURNED_COLOR}; font-weight: bold;"
    if val == "Medium":
        return f"color: {MEDIUM_COLOR}; font-weight: bold;"
    return f"color: {LOW_COLOR}; font-weight: bold;"


def main() -> None:
    """Render the interactive Customer Churn & Sales Business Dashboard."""
    st.title("Customer Churn & Sales Dashboard")
    st.caption("Who is leaving, why, and how much revenue is at risk?")

    clean_df = load_clean_data()
    scored_df = load_scored_data()
    metrics_data = load_model_metrics()
    model_artifact = load_churn_model()

    # Merge scored columns if available so all sidebar filters work seamlessly
    if scored_df is not None:
        score_cols = ["customerID", "churn_probability", "risk_level", "top_reasons"]
        base_df = clean_df.merge(scored_df[score_cols], on="customerID", how="left")
        base_df["expected_revenue_at_risk"] = expected_revenue_at_risk(base_df)
    else:
        base_df = clean_df.copy()

    # ------------------------------------------------------------------
    # Sidebar Filters
    # ------------------------------------------------------------------
    st.sidebar.header("Filter Customers")

    contract_opts = sorted(base_df["Contract"].unique().tolist())
    selected_contracts = st.sidebar.multiselect(
        "Contract Type", contract_opts, default=contract_opts
    )

    internet_opts = sorted(base_df["InternetService"].unique().tolist())
    selected_internet = st.sidebar.multiselect(
        "Internet Service", internet_opts, default=internet_opts
    )

    payment_opts = sorted(base_df["PaymentMethod"].unique().tolist())
    selected_payments = st.sidebar.multiselect(
        "Payment Method", payment_opts, default=payment_opts
    )

    min_tenure = int(base_df["tenure"].min())
    max_tenure = int(base_df["tenure"].max())
    selected_tenure = st.sidebar.slider(
        "Tenure (Months)",
        min_value=min_tenure,
        max_value=max_tenure,
        value=(min_tenure, max_tenure),
    )

    selected_risks = None
    if "risk_level" in base_df.columns:
        risk_opts = ["High", "Medium", "Low"]
        selected_risks = st.sidebar.multiselect(
            "Risk Level", risk_opts, default=risk_opts
        )

    filtered_df = filter_customer_data(
        base_df,
        contracts=selected_contracts,
        internet_services=selected_internet,
        payment_methods=selected_payments,
        tenure_range=selected_tenure,
        risk_levels=selected_risks,
    )

    if filtered_df.empty:
        st.warning("No customers match the selected filters. Adjust the sidebar filters.")
        return

    # ------------------------------------------------------------------
    # Top Row: KPI Cards
    # ------------------------------------------------------------------
    k_churn = churn_rate(filtered_df) * 100
    k_rev_lost = revenue_lost(filtered_df)
    k_ann_lost = annual_revenue_lost(filtered_df)
    k_arpu = arpu(filtered_df)

    if "risk_level" in filtered_df.columns:
        high_risk_active = int(
            ((filtered_df["risk_level"] == "High") & (filtered_df["Churn"] == 0)).sum()
        )
        rev_at_risk = float(filtered_df["expected_revenue_at_risk"].sum())
    else:
        high_risk_active = customers_at_risk(filtered_df)
        rev_at_risk = 0.0

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Churn Rate", format_pct(k_churn))
    c2.metric("Monthly Revenue Lost", format_currency(k_rev_lost))
    c3.metric("Annual Revenue Lost", format_currency(k_ann_lost))
    c4.metric("ARPU", format_currency(k_arpu, decimals=2))
    c5.metric(
        "Customers at Risk",
        f"{high_risk_active:,}",
        help="Active customers in High risk tier (or Month-to-month <=12 mo if model scores not yet generated).",
    )
    c6.metric(
        "Revenue at Risk (Mo)",
        format_currency(rev_at_risk) if "risk_level" in filtered_df.columns else "Pending",
    )

    st.divider()

    # ------------------------------------------------------------------
    # Section 1: Churn Overview
    # ------------------------------------------------------------------
    st.subheader("1. Churn Overview")
    r1_col1, r1_col2 = st.columns(2)
    with r1_col1:
        st.plotly_chart(plot_churn_by_contract(filtered_df), use_container_width=True)
    with r1_col2:
        st.plotly_chart(plot_churn_by_tenure_group(filtered_df), use_container_width=True)

    r2_col1, r2_col2 = st.columns(2)
    with r2_col1:
        st.plotly_chart(plot_churn_by_payment_method(filtered_df), use_container_width=True)
    with r2_col2:
        st.plotly_chart(plot_churn_by_internet_service(filtered_df), use_container_width=True)

    st.divider()

    # ------------------------------------------------------------------
    # Section 2: Revenue Analysis
    # ------------------------------------------------------------------
    st.subheader("2. Revenue Analysis")
    rev_col1, rev_col2, rev_col3 = st.columns(3)
    with rev_col1:
        st.plotly_chart(plot_monthly_charges_by_churn(filtered_df), use_container_width=True)
    with rev_col2:
        st.plotly_chart(plot_revenue_lost_by_contract(filtered_df), use_container_width=True)
    with rev_col3:
        st.plotly_chart(plot_clv_by_segment(filtered_df), use_container_width=True)

    st.divider()

    # ------------------------------------------------------------------
    # Section 3: Model Insights
    # ------------------------------------------------------------------
    st.subheader("3. Model Insights")
    if metrics_data is not None:
        m_col1, m_col2 = st.columns([1.2, 1])
        with m_col1:
            st.markdown("**Model Performance Comparison**")
            metrics_df = pd.DataFrame(metrics_data["models"])
            display_cols = [
                c
                for c in ["model", "recall", "precision", "f1", "roc_auc", "cv_roc_auc"]
                if c in metrics_df.columns
            ]
            st.dataframe(metrics_df[display_cols], use_container_width=True, hide_index=True)

            if model_artifact is not None:
                from src.evaluate import plot_roc_curves

                pipe = model_artifact["pipeline"]
                feat_df = build_features(filtered_df)
                X_eval = feat_df.drop(
                    columns=[c for c in [ID_COL, TARGET_COL] if c in feat_df.columns]
                )
                y_eval = feat_df[TARGET_COL]
                if y_eval.nunique() == 2:
                    y_prob_eval = pipe.predict_proba(X_eval)[:, 1]
                    st.plotly_chart(
                        plot_roc_curves(
                            {model_artifact.get("model_name", "Best Model"): (y_eval, y_prob_eval)}
                        ),
                        use_container_width=True,
                    )

        with m_col2:
            shap_bar_path = PROJECT_ROOT / "reports" / "figures" / "shap_bar.png"
            if shap_bar_path.exists():
                st.markdown("**Top Churn Drivers (SHAP Importance)**")
                st.image(str(shap_bar_path), use_container_width=True)
            else:
                st.info("Run `notebooks/03_modeling.ipynb` or `src/explain.py` to generate `shap_bar.png`.")
    else:
        st.info(
            "Model metrics (`reports/model_metrics.json`) and trained model (`models/churn_model.pkl`) "
            "have not been generated yet. Run `python src/train.py` to populate Model Insights."
        )

    st.divider()

    # ------------------------------------------------------------------
    # Section 4: At-Risk Customers Table
    # ------------------------------------------------------------------
    st.subheader("4. At-Risk Active Customers")
    if "risk_level" in filtered_df.columns:
        at_risk_df = filtered_df[
            (filtered_df["Churn"] == 0)
            & (filtered_df["risk_level"].isin(["High", "Medium"]))
        ].sort_values("churn_probability", ascending=False)

        search_id = st.text_input("Search by Customer ID", placeholder="e.g. 7590-VHVEG")
        if search_id.strip():
            at_risk_df = at_risk_df[
                at_risk_df["customerID"].str.contains(search_id.strip(), case=False, na=False)
            ]

        table_cols = [
            "customerID",
            "Contract",
            "tenure",
            "MonthlyCharges",
            "churn_probability",
            "risk_level",
            "expected_revenue_at_risk",
            "top_reasons",
        ]
        display_risk = at_risk_df[table_cols].copy()

        csv_bytes = display_risk.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download CSV",
            data=csv_bytes,
            file_name="at_risk_customers.csv",
            mime="text/csv",
        )

        styled_table = display_risk.style.map(_style_risk_level, subset=["risk_level"]).format(
            {
                "MonthlyCharges": "${:,.2f}",
                "churn_probability": "{:.1%}",
                "expected_revenue_at_risk": "${:,.2f}",
            }
        )
        st.dataframe(styled_table, use_container_width=True, hide_index=True)
    else:
        st.info("Run `python src/run_scoring.py` to generate risk scores and populate the At-Risk Customers table.")

    st.divider()

    # ------------------------------------------------------------------
    # Section 5: Customer Lookup
    # ------------------------------------------------------------------
    st.subheader("5. Individual Customer Lookup")
    lookup_id = st.text_input("Enter exact Customer ID", placeholder="e.g. 5575-GNVDE")
    if lookup_id.strip():
        match = base_df[base_df["customerID"].str.upper() == lookup_id.strip().upper()]
        if match.empty:
            st.warning(f"No customer found with ID `{lookup_id.strip()}`. Please check the ID and try again.")
        else:
            row = match.iloc[0]
            if "churn_probability" in match.columns and pd.notna(row["churn_probability"]):
                prob = float(row["churn_probability"])
                risk = str(row["risk_level"])
                reasons = str(row.get("top_reasons", ""))
            elif model_artifact is not None:
                feat_row = build_features(match)
                X_row = feat_row.drop(columns=[c for c in [ID_COL, TARGET_COL] if c in feat_row.columns])
                prob = float(model_artifact["pipeline"].predict_proba(X_row)[0, 1])
                risk = assign_risk_level(prob)
                reasons = "; ".join(top_risk_factors(match, model_artifact))
            else:
                prob = None
                risk = "Not scored"
                reasons = "Model not yet trained."

            l1, l2, l3 = st.columns(3)
            l1.metric("Churn Probability", format_pct(prob * 100) if prob is not None else "N/A")
            l2.metric("Risk Level", risk)
            l3.metric("Monthly Charges", format_currency(float(row["MonthlyCharges"]), decimals=2))
            st.markdown(f"**Top 3 Risk Factors:** {reasons}")

    st.divider()

    # ------------------------------------------------------------------
    # Section 6: Dynamic Business Recommendations
    # ------------------------------------------------------------------
    st.subheader("6. Data-Backed Business Recommendations")

    active_df = filtered_df[filtered_df["Churn"] == 0]
    mtm_active = active_df[active_df["Contract"] == "Month-to-month"]
    mtm_churn = filtered_df.loc[filtered_df["Contract"] == "Month-to-month", "Churn"].mean() * 100 if not filtered_df[filtered_df["Contract"] == "Month-to-month"].empty else 0.0
    two_yr_churn = filtered_df.loc[filtered_df["Contract"] == "Two year", "Churn"].mean() * 100 if not filtered_df[filtered_df["Contract"] == "Two year"].empty else 0.0

    echeck_active = active_df[active_df["PaymentMethod"] == "Electronic check"]
    echeck_churn = filtered_df.loc[filtered_df["PaymentMethod"] == "Electronic check", "Churn"].mean() * 100 if not filtered_df[filtered_df["PaymentMethod"] == "Electronic check"].empty else 0.0

    fiber_active = active_df[active_df["InternetService"] == "Fiber optic"]
    fiber_churn = filtered_df.loc[filtered_df["InternetService"] == "Fiber optic", "Churn"].mean() * 100 if not filtered_df[filtered_df["InternetService"] == "Fiber optic"].empty else 0.0

    no_support_active = active_df[
        (active_df["OnlineSecurity"] == "No") | (active_df["TechSupport"] == "No")
    ]
    early_active = active_df[active_df["tenure"] <= 12]
    early_churn = filtered_df.loc[filtered_df["tenure"] <= 12, "Churn"].mean() * 100 if not filtered_df[filtered_df["tenure"] <= 12].empty else 0.0

    recs = [
        f"**1. Migrate Month-to-Month Customers to Annual Plans:** {len(mtm_active):,} active month-to-month customers generate {format_currency(mtm_active['MonthlyCharges'].sum())}/mo. Month-to-month churn is {format_pct(mtm_churn)} vs {format_pct(two_yr_churn)} on two-year contracts—offer a 10–15% loyalty discount for 1-year upgrades.",
        f"**2. Incentivize Auto-Pay Adoption:** {len(echeck_active):,} active customers pay by electronic check (segment churn rate: {format_pct(echeck_churn)}). Offer a one-time bill credit to switch them to automatic bank transfer or credit card billing.",
        f"**3. Address Fiber Optic Price & Reliability Gaps:** {len(fiber_active):,} active Fiber optic subscribers represent {format_currency(fiber_active['MonthlyCharges'].sum())}/mo in recurring revenue, with segment churn at {format_pct(fiber_churn)}. Prioritize proactive service quality checks and bundle discounts.",
        f"**4. Bundle Tech Support & Online Security:** {len(no_support_active):,} active customers lack Online Security or Tech Support. Bundling these protective add-ons at a promotional rate locks in stickier usage.",
        f"**5. Strengthen First-Year Onboarding (0–12 Months):** {len(early_active):,} active customers are in their first 12 months (cohort churn rate: {format_pct(early_churn)}). Implement 30/60/90-day check-ins to guide them past the early-churn cliff.",
    ]
    for rec in recs:
        st.markdown(f"- {rec}")


if __name__ == "__main__":
    main()
