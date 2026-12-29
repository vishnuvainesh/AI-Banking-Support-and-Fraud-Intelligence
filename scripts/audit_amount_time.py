
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    ROOT / "data" / "02_transactions.csv",
    encoding="utf-8-sig"
)

print("=" * 65)
print("AMOUNT AND TIME PATTERN AUDIT")
print("=" * 65)

# 1. Amount ranges by fraud label
print("\n1. AMOUNT DISTRIBUTION BY FRAUD LABEL")

for label, group in df.groupby("fraud_label"):
    print(f"\nLabel {label}:")
    print(f"Minimum: ₹{group['amount_inr'].min():,.2f}")
    print(f"Maximum: ₹{group['amount_inr'].max():,.2f}")
    print(f"Median:  ₹{group['amount_inr'].median():,.2f}")

# 2. Fraud rates across amount ranges
print("\n2. FRAUD RATE BY AMOUNT RANGE")

df["amount_range"] = pd.cut(
    df["amount_inr"],
    bins=[0, 1000, 5000, 10000, 15000, 25000, 50000],
    include_lowest=True
)

amount_analysis = df.groupby(
    "amount_range", observed=False
).agg(
    total=("fraud_label", "count"),
    fraud_count=("fraud_label", "sum"),
    fraud_rate=("fraud_label", "mean")
)

amount_analysis["fraud_rate"] *= 100
print(amount_analysis.round(2))

# 3. Fraud rates by hour
print("\n3. FRAUD RATE BY HOUR")

hour_analysis = df.groupby("hour_of_day").agg(
    total=("fraud_label", "count"),
    fraud_count=("fraud_label", "sum"),
    fraud_rate=("fraud_label", "mean")
)

hour_analysis["fraud_rate"] *= 100
print(hour_analysis.round(2))

# 4. Amount-only threshold check
print("\n4. AMOUNT-ONLY THRESHOLD CHECK")

for threshold in [5000, 10000, 15000, 20000, 25000, 30000]:
    prediction = df["amount_inr"] >= threshold
    accuracy = (prediction == df["fraud_label"].eq(1)).mean() * 100

    print(
        f"Threshold ₹{threshold:>6,}: "
        f"Accuracy = {accuracy:.2f}%"
    )

print("\n" + "=" * 65)
print("AUDIT COMPLETED")
print("=" * 65)
