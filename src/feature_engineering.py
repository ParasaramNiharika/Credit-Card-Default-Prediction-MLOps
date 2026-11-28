
from pathlib import Path
import pandas as pd


# ============================================================
# 1. INPUT AND OUTPUT PATHS
# ============================================================

TRAIN_INPUT = Path("data/processed/train.csv")
TEST_INPUT = Path("data/processed/test.csv")

X_TRAIN_PATH = Path("data/processed/X_train.csv")
X_TEST_PATH = Path("data/processed/X_test.csv")

Y_TRAIN_PATH = Path("data/processed/y_train.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")


# ============================================================
# 2. FEATURE AND TARGET CONFIGURATION
# ============================================================

TARGET = "default"

CATEGORICAL_COLUMNS = [
    "SEX",
    "EDUCATION",
    "MARRIAGE"
]


# ============================================================
# 3. FEATURE TRANSFORMATION FUNCTION
# ============================================================

def transform_split(input_path):

    # Check input file
    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    # Read processed dataset
    data = pd.read_csv(input_path)

    # Remove extra spaces from column names
    data.columns = data.columns.str.strip()

    # Check target column
    if TARGET not in data.columns:
        raise ValueError(
            f"Target column '{TARGET}' is missing."
        )

    # Remove ID column if present
    if "ID" in data.columns:
        data = data.drop(columns=["ID"])

    # Check missing target values
    if data[TARGET].isna().any():
        raise ValueError(
            f"Missing values found in target column '{TARGET}'."
        )

    # Identify feature columns
    FEATURE_COLUMNS = [
        col for col in data.columns
        if col != TARGET
    ]

    if not FEATURE_COLUMNS:
        raise ValueError(
            "No feature columns found in the dataset."
        )

    # Separate features and target
    X = data[FEATURE_COLUMNS].copy()

    y = data[TARGET].copy()

    # Identify categorical columns present in dataset
    categorical_cols = [
        col for col in CATEGORICAL_COLUMNS
        if col in X.columns
    ]

    # Identify numerical columns
    numerical_cols = [
        col for col in X.columns
        if col not in categorical_cols
    ]

    # Ensure numerical columns contain numeric values
    for col in numerical_cols:

        X[col] = pd.to_numeric(
            X[col],
            errors="coerce"
        )

    # Ensure categorical columns are consistent
    for col in categorical_cols:

        X[col] = X[col].apply(
            lambda value: (
                str(value) if pd.notna(value) else value
            )
        )

    # Validate binary target values
    target_values = (
        y.astype(str)
        .str.strip()
        .str.upper()
    )

    if set(target_values.unique()).issubset({"0", "1"}):
        y = target_values.astype(int)

    elif set(target_values.unique()).issubset({"N", "Y"}):
        y = target_values.map({
            "N": 0,
            "Y": 1
        })

    else:
        raise ValueError(
            f"Unexpected target values: "
            f"{target_values.unique().tolist()}"
        )

    return X, y


# ============================================================
# 4. MAIN FUNCTION
# ============================================================

def main():

    # Transform training dataset
    X_train, y_train = transform_split(
        TRAIN_INPUT
    )

    # Transform testing dataset
    X_test, y_test = transform_split(
        TEST_INPUT
    )

    # Create output directory
    X_TRAIN_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save training and testing features
    X_train.to_csv(
        X_TRAIN_PATH,
        index=False
    )

    X_test.to_csv(
        X_TEST_PATH,
        index=False
    )

    # Save training and testing targets
    y_train.to_frame(
        name=TARGET
    ).to_csv(
        Y_TRAIN_PATH,
        index=False
    )

    y_test.to_frame(
        name=TARGET
    ).to_csv(
        Y_TEST_PATH,
        index=False
    )

    # Display results
    print("\nCredit Card Feature Engineering Completed.")

    print(
        f"\nX_train: {X_train.shape}, "
        f"X_test: {X_test.shape}"
    )

    print(
        f"y_train: {y_train.shape}, "
        f"y_test: {y_test.shape}"
    )

    print("\nTraining target distribution:")
    print(y_train.value_counts())

    print("\nTesting target distribution:")
    print(y_test.value_counts())

    print("\nSaved files:")

    print(X_TRAIN_PATH)
    print(X_TEST_PATH)
    print(Y_TRAIN_PATH)
    print(Y_TEST_PATH)


# ============================================================
# 5. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
