
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

df = pd.read_csv(DATA / "02_transactions.csv", encoding="utf-8-sig")

print("=" * 65)
print("FRAUD FEATURE-TO-LABEL RELATIONSHIP CHECK")
print("=" * 65)

features = [
    "is_international",
    "geo_anomaly_flag",
    "velocity_flag",
    "high_amount_flag"
]

for column in features:
    print(f"\n{column} vs fraud_label:")
    print(pd.crosstab(df[column], df["fraud_label"], margins=True))

    # Check whether this feature perfectly matches the fraud label
    yes_rows = df[column].astype(str).str.strip().str.lower().eq("yes")
    matches = (yes_rows == df["fraud_label"].eq(1)).sum()

    print(
        f"Rows where Yes/No exactly matches fraud label: "
        f"{matches}/{len(df)}"
    )

print("\n" + "=" * 65)
print("CHECK COMPLETED")
print("=" * 65)
