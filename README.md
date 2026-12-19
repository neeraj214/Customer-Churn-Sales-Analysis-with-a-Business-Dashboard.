# Customer Churn & Sales Analysis with a Business Dashboard

## Problem Statement
Customer churn directly erodes recurring revenue and increases customer acquisition costs. Telecom providers face high competition and must identify at-risk customers early, understand the drivers behind their departure, and quantify the financial impact to prioritize retention efforts effectively.

## Business Question
**Who is leaving, why, and how much revenue are we losing?**

## Dataset
- **Source**: [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **File**: `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Size**: 7,043 customers, 21 features, target column `Churn`

## Planned KPIs
- **Overall Churn Rate** (%)
- **Monthly & Total Revenue Lost** to churned customers
- **ARPU** (Average Revenue Per User)
- **CLV** (Customer Lifetime Value)
- **Cohort Retention Rate** by customer tenure

## Tech Stack
- **Data & ML**: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `imbalanced-learn`, `shap`
- **Visualization & App**: `plotly`, `matplotlib`, `seaborn`, `streamlit`
- **Environment**: Python 3.10+, Jupyter (`ipykernel`)

## Project Structure
```text
churn-dashboard/
├── data/
│   ├── raw/          # Immutable raw dataset
│   └── processed/    # Cleaned and feature-engineered datasets
├── notebooks/        # Exploratory and validation notebooks
├── src/              # Modular Python scripts
├── app/              # Streamlit dashboard application
├── reports/figures/  # Exported charts and visuals
├── requirements.txt
└── README.md
```
