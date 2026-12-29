
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "02_transactions.csv",
                 encoding="utf-8-sig")

print("=" * 65)
print("FRAUD FEATURE AUDIT")
print("=" * 65)

# Categorical features
categorical_features = [
    "merchant_name",
    "merchant_category",
    "transaction_type",
    "city",
    "day_of_week"
]

for column in categorical_features:
    print(f"\n{'=' * 55}")
    print(f"{column.upper()} vs FRAUD LABEL")
    print("=" * 55)

    summary = (
        df.groupby(column, dropna=False)["fraud_label"]
        .agg(["count", "sum", "mean"])
        .rename(columns={
            "count": "total_transactions",
            "sum": "fraud_transactions",
            "mean": "fraud_rate"
        })
    )

    summary["fraud_rate"] = (
        summary["fraud_rate"] * 100
    ).round(2)

    print(summary.to_string())

# Numerical feature
print("\n" + "=" * 55)
print("AMOUNT INR vs FRAUD LABEL")
print("=" * 55)

print(
    df.groupby("fraud_label")["amount_inr"]
    .describe()
    .round(2)
)

print("\n" + "=" * 65)
print("FEATURE AUDIT COMPLETED")
print("=" * 65)
