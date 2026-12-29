
from pathlib import Path
import pandas as pd
import json
from contextlib import redirect_stdout

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)
REPORT_FILE = REPORT_DIR / "dataset_inspection.txt"


def inspect_csv(file_name, dataset_name):
    file_path = DATA_DIR / file_name

    print("\n" + "=" * 70)
    print(dataset_name)
    print("=" * 70)

    if not file_path.exists():
        print(f"ERROR: File not found: {file_path}")
        return

    try:
        df = pd.read_csv(file_path)

        print("\n1. DATASET SHAPE")
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")

        print("\n2. COLUMN NAMES")
        for column in df.columns:
            print(f"- {column}")

        print("\n3. DATA TYPES")
        print(df.dtypes.to_string())

        print("\n4. MISSING VALUES")
        missing = df.isnull().sum()
        missing_report = pd.DataFrame({
            "Missing_Count": missing,
            "Missing_Percentage": (missing / len(df) * 100).round(2)
        })
        print(missing_report.to_string())
        print(f"\nTotal missing values: {missing.sum()}")

        print("\n5. DUPLICATE ROWS")
        print(f"Duplicate rows: {df.duplicated().sum()}")

        print("\n6. FIRST FIVE RECORDS")
        print(df.head().to_string(index=False))

        print("\n7. NUMERICAL SUMMARY")
        numeric_columns = df.select_dtypes(include="number").columns

        if len(numeric_columns) > 0:
            print(df[numeric_columns].describe().round(2).to_string())
        else:
            print("No numerical columns found.")

        print("\n8. CATEGORICAL DISTRIBUTIONS")
        print("Showing up to 10 values per column.")
        print("Long text, ID and timestamp columns are skipped.")

        skip_columns = {
            "timestamp", "date_created",
            "query_text", "resolution_text"
        }

        categorical_columns = df.select_dtypes(
            include=["object", "category"]
        ).columns

        for column in categorical_columns:

            if column.lower() in skip_columns or column.lower().endswith("_id"):
                continue

            unique_count = df[column].nunique(dropna=False)

            # Skip high-cardinality columns
            if unique_count > 30:
                print(f"\n{column}: Skipped ({unique_count} unique values)")
                continue

            print(f"\n{column} ({unique_count} unique values):")

            counts = df[column].value_counts(dropna=False)
            print(counts.head(10).to_string())

            if len(counts) > 10:
                print(f"... {len(counts) - 10} more values not displayed.")

        if dataset_name == "SUPPORT TICKETS DATASET":
            print("\n9. IMPORTANT TICKET DISTRIBUTIONS")

            for column in ["category", "sub_category",
                           "sentiment", "risk_level", "escalated"]:

                if column in df.columns:
                    print(f"\n{column}:")
                    print(df[column].value_counts(dropna=False).to_string())

        elif dataset_name == "TRANSACTIONS DATASET":
            print("\n9. FRAUD LABEL DISTRIBUTION")

            if "fraud_label" in df.columns:
                print(df["fraud_label"].value_counts(dropna=False).to_string())

                fraud_labels = pd.to_numeric(
                    df["fraud_label"], errors="coerce"
                )

                valid_labels = fraud_labels.dropna()

                if len(valid_labels) > 0:
                    fraud_percentage = (
                        (valid_labels == 1).sum() / len(valid_labels)
                    ) * 100

                    print(f"\nFraud percentage: {fraud_percentage:.2f}%")
            else:
                print("WARNING: fraud_label column not found.")

    except Exception as error:
        print(f"ERROR while inspecting {file_name}: {error}")


def inspect_json(file_name):
    file_path = DATA_DIR / file_name

    print("\n" + "=" * 70)
    print("QA PAIRS JSON DATASET")
    print("=" * 70)

    if not file_path.exists():
        print(f"ERROR: File not found: {file_path}")
        return

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, list):
            records = data
        elif isinstance(data, dict):
            records = data.get("qa_pairs", data.get("data", data))

            if isinstance(records, dict):
                records = [records]
        else:
            records = []

        print(f"\nTotal records: {len(records)}")

        if not records:
            print("No records found or unsupported JSON structure.")
            return

        print("\nAvailable keys:")
        if isinstance(records[0], dict):
            print(list(records[0].keys()))

        for column in ["category", "risk_level"]:
            values = [
                record.get(column, "Unknown")
                for record in records
                if isinstance(record, dict)
            ]

            print(f"\n{column.upper()} DISTRIBUTION")
            print(pd.Series(values).value_counts(dropna=False).to_string())

        print("\nFIRST THREE RECORDS")
        print(json.dumps(records[:3], indent=4, ensure_ascii=False))

    except Exception as error:
        print(f"ERROR while inspecting JSON: {error}")


def verify_policy_files():
    policy_files = [
        "fraud_handling_policy.txt",
        "kyc_policy.txt",
        "loan_processing_policy.txt",
        "refund_dispute_policy.txt"
    ]

    print("\n" + "=" * 70)
    print("POLICY DOCUMENT VERIFICATION")
    print("=" * 70)

    for file_name in policy_files:
        file_path = DATA_DIR / file_name

        if file_path.exists():
            print(f"{file_name}: FOUND ({file_path.stat().st_size} bytes)")
        else:
            print(f"{file_name}: NOT FOUND")


def main():
    with open(REPORT_FILE, "w", encoding="utf-8") as report:
        with redirect_stdout(report):

            print("BANKING AI PROJECT - DATASET INSPECTION REPORT")
            print("=" * 70)

            inspect_csv(
                "01_support_tickets.csv",
                "SUPPORT TICKETS DATASET"
            )

            inspect_csv(
                "02_transactions.csv",
                "TRANSACTIONS DATASET"
            )

            inspect_json("04_qa_pairs.json")
            verify_policy_files()

            print("\n" + "=" * 70)
            print("DATASET INSPECTION COMPLETED")
            print("=" * 70)

    print("\nDataset inspection completed successfully!")
    print(f"Report saved at: {REPORT_FILE}")


if __name__ == "__main__":
    main()
