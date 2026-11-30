"""
Streamlit serving application for the Credit Card Default Prediction MLOps Pipeline.

Features:
- Live credit card default prediction.
- Class probability visualization.
- Production inference logging for drift tracking.
- Model metadata and lineage inspector.
- Real-time data drift monitoring dashboard.
"""

from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

from src.monitor_drift import (
    INFERENCE_LOG_PATH,
    REFERENCE_DATA_PATH,
    analyze_drift,
    load_inference_logs,
    log_inference,
)


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "models" / "model.pkl"

TRAIN_DATA_PATH = BASE_DIR / "data" / "processed" / "train.csv"

SELECTION_PATH = BASE_DIR / "reports" / "model_selection.json"

METRICS_PATH = BASE_DIR / "reports" / "metrics.json"

COMPARISON_PATH = BASE_DIR / "reports" / "model_comparison.csv"


# =========================================================
# DATASET FEATURES
# =========================================================

FEATURES = [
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

TARGET = "default"

INTEGER_FEATURES = [
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
]


# =========================================================
# STREAMLIT CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Credit Card Default MLOps Portal",
    page_icon="💳",
    layout="wide",
)


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_champion_model():

    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


# =========================================================
# LOAD REFERENCE DATA
# =========================================================

@st.cache_data
def load_reference_data():

    if not TRAIN_DATA_PATH.exists():
        return None

    return pd.read_csv(TRAIN_DATA_PATH)


# =========================================================
# LOAD REPORTS
# =========================================================

@st.cache_data(ttl=60)
def load_reports():

    selection = None
    metrics = None

    if SELECTION_PATH.exists():

        with open(SELECTION_PATH, "r", encoding="utf-8") as f:
            selection = json.load(f)

    if METRICS_PATH.exists():

        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    return selection, metrics


# =========================================================
# HELPER FUNCTION: PREDICTION LABEL
# =========================================================

def get_prediction_label(prediction):

    if int(prediction) == 1:
        return "Default Likely"

    return "No Default Expected"


# =========================================================
# HELPER FUNCTION: CREATE INPUT DATA
# FIXED STRING DATATYPE MEDIAN ERROR
# =========================================================

def create_input_data(reference_df):

    input_values = {}

    st.subheader("Customer Financial Information")

    st.write(
        "Enter the customer's credit card and repayment details "
        "to predict the probability of default."
    )

    col1, col2, col3 = st.columns(3)

    columns = [col1, col2, col3]

    for index, feature in enumerate(FEATURES):

        column = columns[index % 3]

        default_value = 0.0

        if (
            reference_df is not None
            and feature in reference_df.columns
        ):
            numeric_series = pd.to_numeric(
                reference_df[feature],
                errors="coerce"
            ).dropna()

            if not numeric_series.empty:
                default_value = float(numeric_series.median())

        with column:

            if feature in ["SEX", "EDUCATION", "MARRIAGE"]:

                if reference_df is None or feature not in reference_df.columns:
                    st.error(
                        "Reference training data is missing. "
                        "Please check data/processed/train.csv."
                    )
                    st.stop()

                options = sorted(
                    reference_df[feature].dropna().unique().tolist()
                )

                if not options:
                    st.error(f"No available categories found for {feature}.")
                    st.stop()

                input_values[feature] = st.selectbox(
                    feature,
                    options=options,
                )

            elif feature in INTEGER_FEATURES:

                input_values[feature] = st.number_input(
                    feature,
                    value=int(round(default_value)),
                    step=1,
                    format="%d",
                )

            else:

                input_values[feature] = st.number_input(
                    feature,
                    value=float(default_value),
                    step=100.0,
                )

    input_df = pd.DataFrame(
        [input_values],
        columns=FEATURES,
    )

    return input_df


# =========================================================
# LOAD APPLICATION COMPONENTS
# =========================================================

try:

    model = load_champion_model()

except Exception as error:

    model = None

    st.error(f"Model loading failed: {error}")


try:

    reference_df = load_reference_data()

except Exception as error:

    reference_df = None

    st.error(f"Reference data loading failed: {error}")


try:

    selection, metrics = load_reports()

except Exception as error:

    selection, metrics = None, None

    st.warning(f"Report loading failed: {error}")


# =========================================================
# SIDEBAR: MODEL INFORMATION
# =========================================================

with st.sidebar:

    st.title("💳 Credit Card MLOps")

    st.caption("Production Model Serving Platform")

    st.divider()

    if model is not None:

        st.subheader("🏆 Active Model")

        st.success("Model Loaded Successfully")

        st.write(f"**Model File:** `{MODEL_PATH.name}`")

        st.write(
            f"**Model Type:** `{type(model).__name__}`"
        )

        if selection and "champion" in selection:

            champion = selection["champion"]

            st.write(
                "**Champion:** "
                + str(
                    champion.get(
                        "display_name",
                        champion.get("model_name", "Unknown"),
                    )
                )
            )

            criteria = champion.get("criteria", {})

            if "validation_accuracy_pct" in criteria:

                st.metric(
                    "Validation Accuracy",
                    f"{criteria['validation_accuracy_pct']:.2f}%",
                )

            if "prediction_time_ms" in criteria:

                st.metric(
                    "Prediction Latency",
                    f"{criteria['prediction_time_ms']:.2f} ms",
                )

    else:

        st.error("Model file not found or failed to load.")

        st.caption(
            "Expected location: models/model.pkl"
        )

    st.divider()

    st.subheader("📡 Live Monitoring")

    try:

        log_df = load_inference_logs(INFERENCE_LOG_PATH)

        st.metric(
            "Total Predictions",
            len(log_df),
        )

    except Exception as error:

        log_df = pd.DataFrame()

        st.warning(f"Monitoring logs unavailable: {error}")

    st.caption(
        "Powered by Python, Scikit-learn, MLflow, DVC and Streamlit"
    )


# =========================================================
# MAIN APPLICATION TABS
# =========================================================

tab_predict, tab_metrics, tab_monitoring = st.tabs(
    [
        "💳 Live Prediction",
        "📊 Model Lineage & Metrics",
        "🛡️ Data Drift Monitoring",
    ]
)


# =========================================================
# TAB 1: LIVE PREDICTION
# =========================================================

with tab_predict:

    st.header("Credit Card Default Prediction")

    st.write(
        "Enter customer financial information below. "
        "The production model will predict whether the customer "
        "is likely to default on credit card payments."
    )

    if model is None:

        st.error(
            f"Model not found at `{MODEL_PATH}`. "
            "Please train and save your model first."
        )

    else:

        input_data = create_input_data(reference_df)

        st.divider()

        if st.button(
            "Predict Credit Default",
            type="primary",
            use_container_width=True,
        ):

            try:

                # Validate feature columns
                input_data = input_data[FEATURES]

                # Model prediction
                prediction = model.predict(input_data)[0]

                prediction_label = get_prediction_label(
                    prediction
                )

                probability_dict = None

                # Calculate probabilities
                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(
                        input_data
                    )[0]

                    classes = model.classes_

                    probability_dict = {
                        str(classes[i]): float(probabilities[i])
                        for i in range(len(classes))
                    }

                # Log production inference
                log_inference(
                    input_data,
                    prediction,
                    probability_dict,
                )

                # Display result
                st.subheader("Prediction Result")

                if int(prediction) == 1:

                    st.error(
                        "⚠️ Predicted Result: Default Likely"
                    )

                else:

                    st.success(
                        "✅ Predicted Result: No Default Expected"
                    )

                st.metric(
                    "Predicted Class",
                    str(int(prediction)),
                )

                st.write(
                    f"**Prediction:** {prediction_label}"
                )

                # Display probabilities
                if probability_dict:

                    st.subheader("Prediction Probability")

                    probability_rows = []

                    for key, value in probability_dict.items():

                        probability_rows.append(
                            {
                                "Class": (
                                    "Default"
                                    if key == "1"
                                    else "No Default"
                                ),
                                "Probability": value,
                                "Probability (%)": round(
                                    value * 100,
                                    2,
                                ),
                            }
                        )

                    probability_df = pd.DataFrame(
                        probability_rows
                    )

                    chart_df = probability_df.set_index(
                        "Class"
                    )["Probability"]

                    st.bar_chart(chart_df)

                    st.dataframe(
                        probability_df,
                        use_container_width=True,
                    )

                st.success(
                    "Prediction successfully logged for production monitoring."
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )


# =========================================================
# TAB 2: MODEL LINEAGE AND METRICS
# =========================================================

with tab_metrics:

    st.header("Model Lineage & Performance Metrics")

    st.write(
        "Inspect the active model, training metrics, "
        "and model comparison results."
    )

    if metrics:

        st.subheader("Model Performance")

        metric_columns = st.columns(4)

        metric_names = [
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
        ]

        for index, metric_name in enumerate(metric_names):

            value = metrics.get(metric_name)

            if value is not None:

                metric_columns[index].metric(
                    metric_name.replace("_", " ").title(),
                    f"{float(value) * 100:.2f}%",
                )

    else:

        st.info(
            "Metrics file not found. "
            "Expected reports/metrics.json"
        )

    st.divider()

    st.subheader("Model Selection Information")

    if selection:

        st.json(selection)

    else:

        st.info(
            "Model selection metadata not found."
        )

    st.divider()

    st.subheader("Model Comparison")

    if COMPARISON_PATH.exists():

        try:

            comparison_df = pd.read_csv(
                COMPARISON_PATH
            )

            st.dataframe(
                comparison_df,
                use_container_width=True,
            )

        except Exception as error:

            st.error(
                f"Unable to read model comparison: {error}"
            )

    else:

        st.info(
            "Model comparison report not found."
        )

# =========================================================
# TAB 3: DATA DRIFT MONITORING
# =========================================================

with tab_monitoring:

    st.header("Production Data Drift Monitoring")

    st.write(
        "Compare production customer inputs against the "
        "training reference dataset using KS tests for "
        "numerical features and Chi-square tests for "
        "categorical features."
    )

    run_check = st.button(
        "Run Drift Check",
        type="primary",
    )

    try:
        log_df = load_inference_logs(INFERENCE_LOG_PATH)

    except Exception as error:
        log_df = pd.DataFrame()
        st.error(f"Unable to load inference logs: {error}")

    if not log_df.empty:

        st.metric(
            "Production Records Logged",
            len(log_df),
        )

        if run_check:

            ref_path = (
                REFERENCE_DATA_PATH
                if REFERENCE_DATA_PATH.exists()
                else TRAIN_DATA_PATH
            )

            if ref_path.exists():

                try:
                    ref_df = pd.read_csv(ref_path)

                    report = analyze_drift(
                        ref_df,
                        log_df,
                    )

                    st.divider()

                    if report["dataset_drift_detected"]:
                        st.error("⚠️ DATA DRIFT DETECTED")
                    else:
                        st.success("✅ HEALTHY DATA DISTRIBUTION")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Drifted Features",
                        (
                            f"{report['drifted_features']} / "
                            f"{report['total_features']}"
                        ),
                    )

                    col2.metric(
                        "Drift Share",
                        f"{report['drift_share_pct']}%",
                    )

                    # Feature-level drift report
                    drift_rows = []

                    for feature, details in report["features"].items():

                        feature_type = details.get(
                            "feature_type",
                            "unknown",
                        )

                        if feature_type == "numerical":
                            test_statistic = details.get(
                                "ks_statistic",
                                0,
                            )
                        else:
                            test_statistic = details.get(
                                "chi_square_statistic",
                                0,
                            )

                        reference_mean = details.get(
                            "reference_mean"
                        )

                        current_mean = details.get(
                            "current_mean"
                        )

                        mean_shift = details.get(
                            "mean_shift"
                        )

                        drift_rows.append({
                            "Feature": feature,

                            "Feature Type": feature_type.title(),

                            "Status": (
                                "DRIFT"
                                if details.get("drift_detected", False)
                                else "HEALTHY"
                            ),

                            "P-value": round(
                                float(details.get("p_value", 0)),
                                4,
                            ),

                            "Test Statistic": round(
                                float(test_statistic),
                                4,
                            ),

                            "Reference Mean": (
                                round(float(reference_mean), 2)
                                if reference_mean is not None
                                else "N/A"
                            ),

                            "Production Mean": (
                                round(float(current_mean), 2)
                                if current_mean is not None
                                else "N/A"
                            ),

                            "Mean Shift": (
                                round(float(mean_shift), 2)
                                if mean_shift is not None
                                else "N/A"
                            ),
                        })

                    drift_df = pd.DataFrame(drift_rows)

                    st.subheader("Feature-Level Drift Report")

                    st.dataframe(
                        drift_df,
                        use_container_width=True,
                    )

                except Exception as error:
                    st.error(
                        f"Drift analysis failed: {error}"
                    )

            else:
                st.warning(
                    "Reference dataset not found."
                )

        else:
            st.info(
                "Click Run Drift Check to analyze production data."
            )

        # Recent inference logs
        with st.expander(
            "View Recent Production Logs (Last 10 Requests)"
        ):
            st.dataframe(
                log_df.tail(10),
                use_container_width=True,
            )

    else:
        st.info(
            "No production predictions logged yet. "
            "Go to Live Prediction and submit a customer record."
        )



# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Credit Card Default Prediction | MLOps Production Dashboard"
)