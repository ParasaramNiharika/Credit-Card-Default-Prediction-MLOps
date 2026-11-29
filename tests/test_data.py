
from pathlib import Path
import pandas as pd

RAW_DATA_PATH = Path("data/ingested/credit_card_defaulters.csv")
TRAIN_DATA_PATH = Path("data/processed/train.csv")
TEST_DATA_PATH = Path("data/processed/test.csv")

EXPECTED_FEATURES = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

EXPECTED_TARGET = "default"
VALID_CLASSES = {0, 1}


def test_raw_dataset_exists_and_valid():
    """Verify raw credit card dataset exists and has valid columns."""

    assert RAW_DATA_PATH.exists(), (
        f"Raw dataset not found at {RAW_DATA_PATH}"
    )

    df = pd.read_csv(RAW_DATA_PATH)

    assert len(df) == 30000, (
        f"Expected 30000 raw rows, got {len(df)}"
    )

    for col in EXPECTED_FEATURES + [EXPECTED_TARGET]:
        assert col in df.columns, f"Missing column: {col}"

    assert df[EXPECTED_FEATURES].isnull().sum().sum() == 0, (
        "Null values found in raw features"
    )

    assert df[EXPECTED_TARGET].isnull().sum() == 0, (
        "Null values found in raw target"
    )

    assert set(df[EXPECTED_TARGET].unique()) == {"Y", "N"}, (
        "Unexpected raw target classes"
    )


def test_preprocessed_splits_exist_and_consistent():
    """Verify train and test sets are consistent after duplicate removal."""

    assert TRAIN_DATA_PATH.exists(), (
        f"Train set not found at {TRAIN_DATA_PATH}"
    )

    assert TEST_DATA_PATH.exists(), (
        f"Test set not found at {TEST_DATA_PATH}"
    )

    raw_df = pd.read_csv(RAW_DATA_PATH)
    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    # Raw dataset duplicate rows are removed during preprocessing.
    expected_rows = len(raw_df.drop_duplicates())
    total_rows = len(train_df) + len(test_df)

    assert total_rows == expected_rows, (
        f"Expected {expected_rows} rows after duplicate removal, "
        f"got {total_rows}"
    )

    for col in EXPECTED_FEATURES + [EXPECTED_TARGET]:
        assert col in train_df.columns, (
            f"Missing {col} in training data"
        )

        assert col in test_df.columns, (
            f"Missing {col} in testing data"
        )

    assert train_df[EXPECTED_FEATURES].isnull().sum().sum() == 0, (
        "Null values found in training features"
    )

    assert test_df[EXPECTED_FEATURES].isnull().sum().sum() == 0, (
        "Null values found in testing features"
    )

    assert set(train_df[EXPECTED_TARGET].unique()) == VALID_CLASSES, (
        "Training data does not contain both classes"
    )

    assert set(test_df[EXPECTED_TARGET].unique()) == VALID_CLASSES, (
        "Testing data does not contain both classes"
    )

    assert not train_df.duplicated().any(), (
        "Duplicate rows found in training data"
    )

    assert not test_df.duplicated().any(), (
        "Duplicate rows found in testing data"
    )
