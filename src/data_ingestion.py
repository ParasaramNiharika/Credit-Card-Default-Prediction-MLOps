
from pathlib import Path
import pandas as pd


# ============================================================
# 1. DATASET PATHS
# ============================================================

RAW_PATH = Path(
    "D:/Credit_Card_DP/Credit Card Defaulter Prediction.csv"
)

OUTPUT_PATH = Path(
    "data/ingested/credit_card_defaulters.csv"
)


# ============================================================
# 2. REQUIRED COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "default",
    "SEX",
    "EDUCATION",
    "MARRIAGE"
]


# ============================================================
# 3. DATA INGESTION FUNCTION
# ============================================================

def main():

    # Check whether the raw dataset exists
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_PATH}. "
            "Put the Credit Card CSV file at this location."
        )

    # Read the dataset
    data = pd.read_csv(RAW_PATH)

    # Remove extra spaces from column names
    data.columns = data.columns.str.strip()

    print("\nRaw dataset loaded successfully.")

    print("\nOriginal dataset shape:")
    print(data.shape)

    # Check required columns
    missing_columns = sorted(
        set(REQUIRED_COLUMNS) - set(data.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Remove rows with missing target values
    data = data.dropna(
        subset=["default"]
    ).copy()

    # Validate target values
    target_values = (
        data["default"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    valid_targets = {"N", "Y", "0", "1"}

    invalid_targets = set(target_values.unique()) - valid_targets

    if invalid_targets:
        raise ValueError(
            f"Invalid target values found: {invalid_targets}"
        )

    # Remove unnecessary ID column if present
    if "ID" in data.columns:
        data = data.drop(columns=["ID"])

    # Check whether dataset is empty
    if data.empty:
        raise ValueError(
            "The input dataset is empty after validation."
        )

    # Create output directory
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save ingested dataset
    data.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nData ingestion completed successfully!")

    print("\nFinal dataset shape:")
    print(data.shape)

    print("\nDataset columns:")
    print(data.columns.tolist())

    print("\nTarget distribution:")
    print(data["default"].value_counts())

    print("\nSaved to:")
    print(OUTPUT_PATH)


# ============================================================
# 4. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
