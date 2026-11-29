
"""
Data Drift Monitoring Module for Credit Card Default Prediction.

Compares production inference logs against baseline training data.
Uses:
- Kolmogorov-Smirnov (KS) test for numerical features.
- Chi-square test for categorical features.

Generates:
- JSON drift report
- HTML dashboard
- Markdown drift alert
"""

from pathlib import Path
import argparse
import datetime
import json
import sys
import os

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

REFERENCE_DATA_PATH = Path("data/processed/train.csv")
INFERENCE_LOG_PATH = Path("data/monitoring/inference_logs.csv")

REPORTS_DIR = Path("reports")

DRIFT_JSON_PATH = REPORTS_DIR / "drift_report.json"
DRIFT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DRIFT_ALERT_MD_PATH = REPORTS_DIR / "drift_alert.md"


# --------------------------------------------------
# FEATURE CONFIGURATION
# --------------------------------------------------

# Typical UCI Credit Card Default dataset columns.
# Update these if your CSV uses different names.

NUMERICAL_FEATURES = [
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

CATEGORICAL_FEATURES = [
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
]

FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

LOG_COLUMNS = [
    "timestamp",
] + FEATURE_COLUMNS + [
    "predicted_class",
    "prediction_probability",
]


# --------------------------------------------------
# LOAD INFERENCE LOGS
# --------------------------------------------------

def load_inference_logs(log_path=INFERENCE_LOG_PATH):

    """Load production inference logs safely."""

    if not log_path.exists() or log_path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS)

    try:
        df = pd.read_csv(log_path)

    except Exception:
        try:
            df = pd.read_csv(log_path, on_bad_lines="skip")
        except Exception:
            return pd.DataFrame(columns=LOG_COLUMNS)

    for col in LOG_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    return df


# --------------------------------------------------
# LOG PRODUCTION INFERENCE
# --------------------------------------------------

def log_inference(
    input_df,
    prediction,
    probability=None,
    log_path=INFERENCE_LOG_PATH
):

    """Append a production prediction to the monitoring log."""

    log_path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "timestamp": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),

        "predicted_class": prediction,

        "prediction_probability": (
            probability if probability is not None else np.nan
        ),
    }

    for col in FEATURE_COLUMNS:
        row[col] = (
            input_df[col].iloc[0]
            if col in input_df.columns
            else np.nan
        )

    df = pd.DataFrame([row], columns=LOG_COLUMNS)

    header = (
        not log_path.exists()
        or log_path.stat().st_size == 0
    )

    df.to_csv(
        log_path,
        mode="a",
        index=False,
        header=header
    )


# --------------------------------------------------
# GENERATE SAMPLE INFERENCE DATA
# --------------------------------------------------

def generate_sample_inferences(
    n_samples=100,
    drift=False,
    log_path=INFERENCE_LOG_PATH
):

    """Generate synthetic credit card inference logs."""

    log_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(42)

    data = {}

    # Numerical features
    for col in NUMERICAL_FEATURES:

        if col == "LIMIT_BAL":
            mean, std = (350000, 80000) if drift else (160000, 100000)

        elif col == "AGE":
            mean, std = (55, 8) if drift else (35, 9)

        elif col.startswith("BILL_AMT"):
            mean, std = (80000, 30000) if drift else (45000, 50000)

        elif col.startswith("PAY_AMT"):
            mean, std = (15000, 8000) if drift else (5000, 10000)

        else:
            mean, std = 0, 1

        values = rng.normal(mean, std, n_samples)

        if col in ["LIMIT_BAL", "AGE"]:
            values = np.maximum(values, 0)

        data[col] = np.round(values, 2)

    # Categorical features
    for col in CATEGORICAL_FEATURES:

        if col.startswith("PAY"):
            choices = [-2, -1, 0, 1, 2, 3, 4]
            probabilities = (
                [0.01, 0.02, 0.03, 0.25, 0.25, 0.24, 0.20]
                if drift
                else [0.05, 0.10, 0.55, 0.15, 0.08, 0.05, 0.02]
            )

        elif col == "SEX":
            choices = [1, 2]
            probabilities = [0.5, 0.5]

        elif col == "EDUCATION":
            choices = [1, 2, 3, 4]
            probabilities = (
                [0.1, 0.2, 0.6, 0.1]
                if drift
                else [0.4, 0.35, 0.2, 0.05]
            )

        elif col == "MARRIAGE":
            choices = [1, 2, 3]
            probabilities = [0.4, 0.5, 0.1]

        data[col] = rng.choice(
            choices,
            size=n_samples,
            p=probabilities
        )

    # Mock predictions
    data["predicted_class"] = rng.choice(
        [0, 1],
        size=n_samples,
        p=[0.75, 0.25] if drift else [0.78, 0.22]
    )

    data["prediction_probability"] = np.round(
        rng.uniform(0.5, 0.99, n_samples),
        4
    )

    data["timestamp"] = [
        (
            datetime.datetime.now(datetime.timezone.utc)
            - datetime.timedelta(minutes=i * 5)
        ).isoformat()
        for i in range(n_samples)
    ]

    df = pd.DataFrame(data, columns=LOG_COLUMNS)

    df.to_csv(log_path, index=False)

    print(
        f"Generated {n_samples} sample inference logs "
        f"(drift={drift}) at {log_path}"
    )

    return df


# --------------------------------------------------
# NUMERICAL DRIFT ANALYSIS
# --------------------------------------------------

def analyze_numerical_drift(
    reference_df,
    current_df,
    threshold=0.05
):

    """Detect numerical feature drift using KS test."""

    results = {}

    for col in NUMERICAL_FEATURES:

        if col not in reference_df or col not in current_df:
            continue

        ref = pd.to_numeric(
            reference_df[col],
            errors="coerce"
        ).dropna()

        cur = pd.to_numeric(
            current_df[col],
            errors="coerce"
        ).dropna()

        if len(ref) < 2 or len(cur) < 2:
            continue

        ks_stat, p_value = ks_2samp(ref, cur)

        results[col] = {
            "feature_type": "numerical",
            "drift_detected": bool(p_value < threshold),
            "p_value": float(p_value),
            "ks_statistic": float(ks_stat),
            "reference_mean": float(ref.mean()),
            "current_mean": float(cur.mean()),
            "mean_shift": float(cur.mean() - ref.mean()),
        }

    return results


# --------------------------------------------------
# CATEGORICAL DRIFT ANALYSIS
# --------------------------------------------------

def analyze_categorical_drift(
    reference_df,
    current_df,
    threshold=0.05
):

    """Detect categorical drift using Chi-square test."""

    results = {}

    for col in CATEGORICAL_FEATURES:

        if col not in reference_df or col not in current_df:
            continue

        ref = reference_df[col].dropna().astype(str)
        cur = current_df[col].dropna().astype(str)

        if len(ref) == 0 or len(cur) == 0:
            continue

        categories = sorted(
            set(ref.unique()) | set(cur.unique())
        )

        ref_counts = ref.value_counts().reindex(
            categories,
            fill_value=0
        )

        cur_counts = cur.value_counts().reindex(
            categories,
            fill_value=0
        )

        contingency = np.array([
            ref_counts.values,
            cur_counts.values
        ])

        if contingency.shape[1] < 2:
            continue

        try:
            chi2, p_value, _, _ = chi2_contingency(
                contingency
            )

        except ValueError:
            continue

        results[col] = {
            "feature_type": "categorical",
            "drift_detected": bool(p_value < threshold),
            "p_value": float(p_value),
            "chi_square_statistic": float(chi2),
            "reference_categories": ref_counts.to_dict(),
            "current_categories": cur_counts.to_dict(),
        }

    return results


# --------------------------------------------------
# COMPLETE DRIFT ANALYSIS
# --------------------------------------------------

def analyze_drift(
    reference_df,
    current_df,
    p_value_threshold=0.05,
    dataset_drift_threshold=0.5
):

    """Analyze numerical and categorical feature drift."""

    numerical_results = analyze_numerical_drift(
        reference_df,
        current_df,
        p_value_threshold
    )

    categorical_results = analyze_categorical_drift(
        reference_df,
        current_df,
        p_value_threshold
    )

    features = {
        **numerical_results,
        **categorical_results
    }

    drifted_count = sum(
        1 for result in features.values()
        if result["drift_detected"]
    )

    total_features = len(features)

    drift_share = (
        drifted_count / total_features
        if total_features > 0
        else 0
    )

    dataset_drift = (
        drift_share >= dataset_drift_threshold
    )

    return {
        "timestamp": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),

        "reference_samples": len(reference_df),
        "current_samples": len(current_df),

        "total_features": total_features,
        "drifted_features": drifted_count,

        "drift_share_pct": round(
            drift_share * 100, 2
        ),

        "dataset_drift_detected": bool(dataset_drift),

        "dataset_drift_threshold_pct": (
            dataset_drift_threshold * 100
        ),

        "features": features
    }


# --------------------------------------------------
# HTML REPORT
# --------------------------------------------------

def render_html_report(report):

    """Generate HTML dashboard."""

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    status = (
        "DRIFT DETECTED"
        if report["dataset_drift_detected"]
        else "DISTRIBUTION HEALTHY"
    )

    color = (
        "#ef4444"
        if report["dataset_drift_detected"]
        else "#10b981"
    )

    cards = ""

    for feature, data in report["features"].items():

        feature_color = (
            "#ef4444"
            if data["drift_detected"]
            else "#10b981"
        )

        feature_status = (
            "DRIFT"
            if data["drift_detected"]
            else "PASS"
        )

        cards += f"""
        <div class="card">
            <h3>{feature}</h3>
            <span style="background:{feature_color}">
                {feature_status}
            </span>
            <p>Type: {data['feature_type']}</p>
            <p>p-value: {data['p_value']:.5f}</p>
        </div>
        """

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Credit Card Data Drift Report</title>
        <style>
            body {{
                font-family: Arial;
                background: #f1f5f9;
                padding: 30px;
            }}
            .container {{
                max-width: 1000px;
                margin: auto;
            }}
            .header, .card {{
                background: white;
                padding: 20px;
                margin-bottom: 15px;
                border-radius: 10px;
            }}
            .status {{
                color: white;
                background: {color};
                padding: 10px;
                border-radius: 8px;
            }}
            .card span {{
                color: white;
                padding: 6px 12px;
                border-radius: 8px;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>Credit Card Default Prediction</h1>
                <h2>Production Data Drift Monitoring</h2>
                <h3 class="status">{status}</h3>
                <p>Reference samples:
                    {report['reference_samples']}</p>
                <p>Production samples:
                    {report['current_samples']}</p>
                <p>Drifted features:
                    {report['drifted_features']}/
                    {report['total_features']}</p>
                <p>Drift share:
                    {report['drift_share_pct']}%</p>
            </div>
            <h2>Feature Drift Results</h2>
            {cards}
        </div>
    </body>
    </html>
    """

    DRIFT_HTML_PATH.write_text(
        html,
        encoding="utf-8"
    )


# --------------------------------------------------
# MARKDOWN ALERT REPORT
# --------------------------------------------------

def generate_alert_markdown(report):

    """Generate Markdown drift alert."""

    status = (
        "PRODUCTION DATA DRIFT DETECTED"
        if report["dataset_drift_detected"]
        else "PRODUCTION DATA HEALTHY"
    )

    rows = []

    for feature, data in report["features"].items():

        flag = (
            "DRIFT"
            if data["drift_detected"]
            else "OK"
        )

        rows.append(
            f"| {feature} | {data['feature_type']} | "
            f"{flag} | {data['p_value']:.5f} |"
        )

    table = "\n".join(rows)

    action = (
        "Continuous training and investigation recommended."
        if report["dataset_drift_detected"]
        else "No immediate action required."
    )

    markdown = f"""
# {status}

## Monitoring Summary

- Timestamp: {report['timestamp']}
- Reference samples: {report['reference_samples']}
- Production samples: {report['current_samples']}
- Drifted features: {report['drifted_features']}
- Drift share: {report['drift_share_pct']}%

## Feature Drift Results

| Feature | Type | Status | p-value |
|---|---|---|---|
{table}

## Recommended Action

{action}
"""

    DRIFT_ALERT_MD_PATH.write_text(
        markdown,
        encoding="utf-8"
    )

    return markdown


# --------------------------------------------------
# WEBHOOK ALERT
# --------------------------------------------------

def send_drift_alert(report, webhook_url=None):

    """Send alert to configured webhook."""

    import urllib.request

    if not report["dataset_drift_detected"]:
        return False

    target_url = (
        webhook_url
        or os.getenv("ALERT_WEBHOOK_URL")
    )

    if not target_url:
        print("No webhook configured.")
        return False

    payload = {
        "text": (
            "Credit Card Production Data Drift Detected!\n"
            f"Drifted features: {report['drifted_features']}/"
            f"{report['total_features']}\n"
            f"Drift share: {report['drift_share_pct']}%"
        )
    }

    request = urllib.request.Request(
        target_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        }
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=10
        ) as response:

            print(
                f"Alert delivered: HTTP {response.status}"
            )

            return True

    except Exception as error:

        print(f"Alert delivery failed: {error}")

        return False


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Credit Card Data Drift Monitoring"
    )

    parser.add_argument(
        "--reference",
        type=Path,
        default=REFERENCE_DATA_PATH
    )

    parser.add_argument(
        "--logs",
        type=Path,
        default=INFERENCE_LOG_PATH
    )

    parser.add_argument(
        "--generate-sample-data",
        action="store_true"
    )

    parser.add_argument(
        "--simulate-drift",
        action="store_true"
    )

    parser.add_argument(
        "--fail-on-drift",
        action="store_true"
    )

    parser.add_argument(
        "--webhook-url",
        type=str,
        default=None
    )

    args = parser.parse_args()

    # Load reference dataset
    if not args.reference.exists():

        print(
            f"Reference dataset not found: {args.reference}"
        )

        sys.exit(1)

    reference_df = pd.read_csv(args.reference)

    # Validate required features
    missing = [
        col for col in FEATURE_COLUMNS
        if col not in reference_df.columns
    ]

    if missing:
        print(
            "Missing required columns in reference data:",
            missing
        )
        sys.exit(1)

    # Load production logs
    logs_df = load_inference_logs(args.logs)

    if (
        len(logs_df) < 5
        or args.generate_sample_data
        or args.simulate_drift
    ):

        if args.generate_sample_data or args.simulate_drift:

            logs_df = generate_sample_inferences(
                n_samples=100,
                drift=args.simulate_drift,
                log_path=args.logs
            )

        else:

            print(
                "Insufficient logs. Generating sample traffic."
            )

            logs_df = generate_sample_inferences(
                n_samples=100,
                drift=False,
                log_path=args.logs
            )

    # Validate production log columns
    missing_logs = [
        col for col in FEATURE_COLUMNS
        if col not in logs_df.columns
    ]

    if missing_logs:
        print(
            "Missing features in inference logs:",
            missing_logs
        )
        sys.exit(1)

    # Analyze drift
    report = analyze_drift(
        reference_df,
        logs_df
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # JSON report
    with open(
        DRIFT_JSON_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    # HTML report
    render_html_report(report)

    # Markdown report
    generate_alert_markdown(report)

    # Webhook alert
    if report["dataset_drift_detected"]:

        send_drift_alert(
            report,
            webhook_url=args.webhook_url
        )

    # Console output
    print("\n===================================")
    print("CREDIT CARD DATA DRIFT REPORT")
    print("===================================")

    print(
        "Status:",
        "DRIFT DETECTED"
        if report["dataset_drift_detected"]
        else "DISTRIBUTION HEALTHY"
    )

    print(
        f"Drifted features: "
        f"{report['drifted_features']}/"
        f"{report['total_features']}"
    )

    print(
        f"Drift share: "
        f"{report['drift_share_pct']}%"
    )

    for feature, data in report["features"].items():

        status = (
            "DRIFT"
            if data["drift_detected"]
            else "OK"
        )

        print(
            f"{feature:15s} "
            f"[{status}] "
            f"p-value={data['p_value']:.5f}"
        )

    print("\nReports generated:")

    print(DRIFT_JSON_PATH)
    print(DRIFT_HTML_PATH)
    print(DRIFT_ALERT_MD_PATH)

    # Quality gate
    if (
        args.fail_on_drift
        and report["dataset_drift_detected"]
    ):

        print(
            "\nQuality Gate Failed: "
            "Production data drift detected!"
        )

        sys.exit(1)


if __name__ == "__main__":
    main()
