
import numpy as np
import pandas as pd
import pytest

from src.monitor_drift import (
    FEATURE_COLUMNS,
    analyze_drift,
    generate_alert_markdown,
    log_inference,
    send_drift_alert,
)

# Credit Card Default Prediction uses 23 input features.
# These are the 14 numerical features used by the drift analysis.
NUMERIC_FEATURES = [
    "LIMIT_BAL",
    "AGE",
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


def create_sample_input():
    """Create one valid credit card prediction input."""
    sample = {
        "LIMIT_BAL": 100000,
        "AGE": 30,
        "BILL_AMT1": 5000,
        "BILL_AMT2": 4500,
        "BILL_AMT3": 4000,
        "BILL_AMT4": 3500,
        "BILL_AMT5": 3000,
        "BILL_AMT6": 2500,
        "PAY_AMT1": 1000,
        "PAY_AMT2": 1200,
        "PAY_AMT3": 1500,
        "PAY_AMT4": 1300,
        "PAY_AMT5": 1100,
        "PAY_AMT6": 900,
        "SEX": 2,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "PAY_0": 1,
        "PAY_2": 1,
        "PAY_3": 1,
        "PAY_4": 1,
        "PAY_5": 0,
        "PAY_6": 0,
    }

    return pd.DataFrame([sample])[FEATURE_COLUMNS]


def test_log_inference_writes_record(tmp_path):
    """Verify that inference logging writes a valid record."""

    test_log = tmp_path / "test_logs.csv"

    input_sample = create_sample_input()

    log_inference(
        input_sample,
        1,
        {"0": 0.10, "1": 0.90},
        log_path=test_log,
    )

    assert test_log.exists()

    logged_df = pd.read_csv(test_log)

    assert len(logged_df) == 1
    assert "timestamp" in logged_df.columns
    assert "predicted_class" in logged_df.columns


def test_analyze_drift_no_drift_when_identical():
    """Verify that identical distributions report no drift."""

    rng = np.random.RandomState(42)

    data = {
        col: rng.normal(5.0, 1.0, 150)
        for col in NUMERIC_FEATURES
    }

    ref_df = pd.DataFrame(data)
    curr_df = ref_df.copy()

    report = analyze_drift(ref_df, curr_df)

    assert report["dataset_drift_detected"] is False
    assert report["drifted_features"] == 0
    assert report["drift_share_pct"] == 0.0


def test_analyze_drift_detects_distribution_shift():
    """Verify that significant numerical shifts are detected."""

    rng = np.random.RandomState(42)

    ref_data = {
        col: rng.normal(5.0, 0.5, 150)
        for col in NUMERIC_FEATURES
    }

    curr_data = {
        col: rng.normal(15.0, 0.5, 150)
        for col in NUMERIC_FEATURES
    }

    ref_df = pd.DataFrame(ref_data)
    curr_df = pd.DataFrame(curr_data)

    report = analyze_drift(ref_df, curr_df)

    assert report["dataset_drift_detected"] is True
    assert report["drifted_features"] == len(NUMERIC_FEATURES)


def test_generate_alert_markdown_creates_valid_report():
    """Verify that the drift alert markdown is generated."""

    rng = np.random.RandomState(42)

    ref_df = pd.DataFrame({
        col: rng.normal(5.0, 0.5, 100)
        for col in NUMERIC_FEATURES
    })

    curr_df = pd.DataFrame({
        col: rng.normal(10.0, 0.5, 100)
        for col in NUMERIC_FEATURES
    })

    report = analyze_drift(ref_df, curr_df)

    md_text = generate_alert_markdown(report)

    assert isinstance(md_text, str)
    assert len(md_text) > 0
    assert "DATA DRIFT DETECTED" in md_text


def test_send_drift_alert_graceful_without_webhook():
    """Verify that missing webhook does not crash alert handling."""

    report = {
        "dataset_drift_detected": True,
        "drifted_features": 4,
        "total_features": 14,
        "drift_share_pct": 28.57,
    }

    result = send_drift_alert(
        report,
        webhook_url=None,
    )

    assert result is False
