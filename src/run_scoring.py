"""CLI entrypoint to score all customers and save data/processed/scored_customers.csv."""

from __future__ import annotations

from pathlib import Path
import sys
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.scoring import (
    assign_risk_level,
    expected_revenue_at_risk,
    explain_top_risk_factors_batch,
    score_customers,
)


def main() -> None:
    """Load cleaned data and trained model, score customers, and export CSV."""
    clean_path = PROJECT_ROOT / "data" / "processed" / "telco_clean.csv"
    model_path = PROJECT_ROOT / "models" / "churn_model.pkl"
    out_path = PROJECT_ROOT / "data" / "processed" / "scored_customers.csv"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python src/train.py` first."
        )

    df = pd.read_csv(clean_path)
    model_artifact = joblib.load(model_path)

    scored = score_customers(df, model_artifact)
    scored["risk_level"] = scored["churn_probability"].apply(assign_risk_level)
    scored["expected_revenue_at_risk"] = expected_revenue_at_risk(scored)
    scored["top_reasons"] = explain_top_risk_factors_batch(df, model_artifact, top_n=3)

    export_cols = [
        "customerID",
        "Contract",
        "tenure",
        "MonthlyCharges",
        "Churn",
        "churn_probability",
        "risk_level",
        "top_reasons",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored[export_cols].to_csv(out_path, index=False)

    risk_counts = scored["risk_level"].value_counts()
    total_rev_at_risk = float(scored["expected_revenue_at_risk"].sum())

    print(f"Saved scored customers to: {out_path.relative_to(PROJECT_ROOT)}")
    print("\nRisk Level Counts (All Customers):")
    for level in ["High", "Medium", "Low"]:
        print(f"  {level:6s}: {int(risk_counts.get(level, 0)):,}")
    print(f"\nTotal Monthly Expected Revenue at Risk (Active): ${total_rev_at_risk:,.2f}")


if __name__ == "__main__":
    main()
