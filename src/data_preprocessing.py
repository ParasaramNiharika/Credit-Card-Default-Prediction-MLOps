
from pathlib import Path
import pandas as pd
import yaml

from sklearn.model_selection import train_test_split


# ============================================================
# 1. DATASET PATHS
# ============================================================

INPUT_PATH = Path("data/ingested/credit_card_defaulters.csv")

TRAIN_PATH = Path("data/processed/train.csv")

TEST_PATH = Path("data/processed/test.csv")

TARGET = "default"


# ============================================================
# 2. MAIN FUNCTION
# ============================================================

def main():

    # Load configuration parameters
    with open("params.yaml", "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    # Check whether input dataset exists
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}"
        )

    # Read ingested dataset
    data = pd.read_csv(INPUT_PATH)

    # Remove extra spaces from column names
    data.columns = data.columns.str.strip()

    print("\nCredit Card Default Dataset loaded successfully.")
    print(f"Original dataset shape: {data.shape}")

    # Remove exact duplicate records before splitting
    before = len(data)

    data = data.drop_duplicates().reset_index(drop=True)

    print(f"Removed {before - len(data)} duplicate rows.")

    # Check target column
    if TARGET not in data.columns:
        raise ValueError(
            f"Target column '{TARGET}' is missing."
        )

    # Remove rows with missing target values
    data = data.dropna(subset=[TARGET]).copy()

    if data.empty:
        raise ValueError(
            "Dataset is empty after removing missing target values."
        )

    # Separate features and target
    X = data.drop(columns=[TARGET])

    y = data[TARGET]

    # Remove ID column if present
    id_columns = [
        col for col in X.columns
        if col.strip().upper() == "ID"
    ]

    if id_columns:
        X = X.drop(columns=id_columns)

    # Convert target values into binary format
    target_values = (
        y.astype(str)
        .str.strip()
        .str.upper()
    )

    if set(target_values.unique()).issubset({"N", "Y"}):
        y = target_values.map({
            "N": 0,
            "Y": 1
        })

    elif set(target_values.unique()).issubset({"0", "1"}):
        y = target_values.astype(int)

    else:
        raise ValueError(
            f"Unexpected target values: {target_values.unique().tolist()}"
        )

    # Load train-test split parameters
    test_size = float(params["test_size"])

    random_state = int(params["random_state"])

    # Split dataset into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Combine features and target
    train = X_train.copy()

    train[TARGET] = y_train

    test = X_test.copy()

    test[TARGET] = y_test

    # Create output directories
    TRAIN_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    TEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save training and testing datasets
    train.to_csv(
        TRAIN_PATH,
        index=False
    )

    test.to_csv(
        TEST_PATH,
        index=False
    )

    # Display results
    print("\nCredit Card Dataset Split Completed!")

    print(f"\nTraining data: {train.shape}")

    print(f"Testing data: {test.shape}")

    print("\nTraining target distribution:")
    print(train[TARGET].value_counts())

    print("\nTesting target distribution:")
    print(test[TARGET].value_counts())

    print(f"\nSaved: {TRAIN_PATH}")

    print(f"Saved: {TEST_PATH}")


# ============================================================
# 3. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
