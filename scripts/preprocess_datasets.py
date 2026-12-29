
from pathlib import Path
import pandas as pd

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "data_processed"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load original datasets
tickets = pd.read_csv(
    DATA_DIR / "01_support_tickets.csv",
    encoding="utf-8-sig"
)

transactions = pd.read_csv(
    DATA_DIR / "02_transactions.csv",
    encoding="utf-8-sig"
)

# Required columns
ticket_required = [
    "ticket_id", "date_created", "customer_id",
    "category", "query_text", "sentiment"
]

transaction_required = [
    "transaction_id", "amount_inr",
    "hour_of_day", "day_of_week", "fraud_label"
]

# Validate required columns
for column in ticket_required:
    if column not in tickets.columns:
        raise ValueError(f"Missing ticket column: {column}")

for column in transaction_required:
    if column not in transactions.columns:
        raise ValueError(f"Missing transaction column: {column}")

# Remove unnecessary spaces from text columns
for df in [tickets, transactions]:
    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].str.strip()

# Convert date columns
tickets["date_created"] = pd.to_datetime(
    tickets["date_created"], errors="coerce"
)

transactions["timestamp"] = pd.to_datetime(
    transactions["timestamp"], errors="coerce"
)

# Validate fraud labels
transactions["fraud_label"] = pd.to_numeric(
    transactions["fraud_label"], errors="raise"
)

if not transactions["fraud_label"].isin([0, 1]).all():
    raise ValueError("Fraud labels must contain only 0 and 1.")

# Create baseline fraud dataset
baseline = transactions[
    ["amount_inr", "hour_of_day", "day_of_week", "fraud_label"]
].copy()

# Save cleaned datasets
tickets.to_csv(
    OUTPUT_DIR / "support_tickets_clean.csv",
    index=False
)

transactions.to_csv(
    OUTPUT_DIR / "transactions_clean.csv",
    index=False
)

baseline.to_csv(
    OUTPUT_DIR / "fraud_model_baseline.csv",
    index=False
)

# Display results
print("\nDATASET PREPROCESSING COMPLETED")
print("-" * 40)

print(f"Support tickets: {len(tickets)} records")
print(f"Transactions: {len(transactions)} records")
print(f"Fraud baseline: {len(baseline)} records")

print("\nFraud label distribution:")
print(baseline["fraud_label"].value_counts().sort_index())

print("\nSaved files:")
for file in OUTPUT_DIR.glob("*.csv"):
    print(f"- {file.name}")

print("\nOutput directory:", OUTPUT_DIR)
