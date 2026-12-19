"""CLI entrypoint to run the Telco Customer Churn data cleaning pipeline."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from data_cleaning import clean_data


def main() -> None:
    """Load raw Telco data, clean it, save to processed/, and print summary stats."""
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    processed_dir = project_root / "data" / "processed"
    processed_path = processed_dir / "telco_clean.csv"

    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(raw_path)
    clean_df = clean_data(raw_df)
    clean_df.to_csv(processed_path, index=False)

    churn_rate = clean_df["Churn"].mean() * 100
    print(f"Saved cleaned dataset to: {processed_path.relative_to(project_root)}")
    print(f"Raw shape: {raw_df.shape} -> Clean shape: {clean_df.shape}")
    print(f"TotalCharges nulls: {clean_df['TotalCharges'].isna().sum()}")
    print(f"Churn values: {sorted(clean_df['Churn'].unique().tolist())}")
    print(f"Churn rate: {churn_rate:.2f}%")
    print("\nData types:")
    print(clean_df.dtypes)


if __name__ == "__main__":
    main()
