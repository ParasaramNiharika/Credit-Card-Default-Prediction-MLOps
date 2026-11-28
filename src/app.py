
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="wide"
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "ingested" /
    "credit_card_defaulters.csv"
)

ARTIFACT_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "best_model.pkl"

TARGET_COLUMN = "default"

RANDOM_STATE = 42


# ============================================================
# 3. LOAD DATASET
# ============================================================

@st.cache_data
def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    data.columns = data.columns.str.strip()

    if TARGET_COLUMN not in data.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found."
        )

    data = data.dropna(subset=[TARGET_COLUMN]).copy()

    return data


# ============================================================
# 4. TARGET ENCODING
# ============================================================

def encode_target(target):

    values = (
        target.astype(str)
        .str.strip()
        .str.upper()
    )

    unique_values = set(values.unique())

    if unique_values == {"N", "Y"}:
        return values.map({"N": 0, "Y": 1})

    if unique_values == {"0", "1"}:
        return values.astype(int)

    if unique_values == {"NO", "YES"}:
        return values.map({"NO": 0, "YES": 1})

    if unique_values == {"FALSE", "TRUE"}:
        return values.map({"FALSE": 0, "TRUE": 1})

    raise ValueError(
        "Unsupported target values: "
        f"{sorted(unique_values)}. "
        "Expected N/Y, 0/1, NO/YES or FALSE/TRUE."
    )


# ============================================================
# 5. TRAIN AND SAVE MODEL
# ============================================================

def train_and_save_model(data):

    st.info("Training the prediction model. Please wait...")

    # Separate input features and target
    X = data.drop(
        columns=[TARGET_COLUMN]
    ).copy()

    # Remove ID column if available
    id_columns = [
        col for col in X.columns
        if col.strip().lower() == "id"
    ]

    X = X.drop(columns=id_columns)

    y = encode_target(data[TARGET_COLUMN])

    if y.isna().any():
        raise ValueError("Target encoding produced missing values.")

    if y.nunique() != 2:
        raise ValueError("The target must contain exactly two classes.")

    if y.value_counts().min() < 2:
        raise ValueError(
            "Each target class must contain at least two records."
        )

    # Identify categorical and numerical features
    known_categorical = [
        "SEX",
        "EDUCATION",
        "MARRIAGE"
    ]

    categorical_columns = [
        col for col in X.columns
        if (
            X[col].dtype == "object"
            or X[col].dtype.name == "category"
            or col.upper() in known_categorical
        )
    ]

    numerical_columns = [
        col for col in X.columns
        if col not in categorical_columns
    ]

    # Convert numerical columns to numeric values
    for col in numerical_columns:
        X[col] = pd.to_numeric(
            X[col],
            errors="coerce"
        )

    # Convert categorical columns to strings
    for col in categorical_columns:
        X[col] = X[col].apply(
            lambda value: (
                str(value) if pd.notna(value) else np.nan
            )
        )

    # Numerical preprocessing
    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]
    )

    # Categorical preprocessing
    try:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True
        )
    except TypeError:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse=True
        )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                encoder
            )
        ]
    )

    # Combine preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        ]
    )

    # Complete machine learning pipeline
    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                    n_jobs=-1
                )
            )
        ]
    )

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Train model
    model.fit(X_train, y_train)

    # Evaluate model
    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    # Save complete fitted pipeline and feature information
    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        {
            "model": model,
            "feature_columns": list(X.columns),
            "categorical_columns": categorical_columns,
            "numerical_columns": numerical_columns,
            "accuracy": accuracy
        },
        MODEL_PATH
    )

    return accuracy


# ============================================================
# 6. LOAD OR TRAIN MODEL
# ============================================================

@st.cache_resource
def load_or_train_model():

    data = load_data()

    if MODEL_PATH.exists():

        saved_data = joblib.load(MODEL_PATH)

        return saved_data

    train_and_save_model(data)

    saved_data = joblib.load(MODEL_PATH)

    return saved_data


# ============================================================
# 7. APPLICATION HEADER
# ============================================================

st.title("💳 Credit Card Default Prediction")

st.write(
    "A Machine Learning application to predict "
    "whether a credit card customer is likely to default."
)

st.divider()


# ============================================================
# 8. LOAD DATA AND MODEL
# ============================================================

try:

    data = load_data()

    saved_data = load_or_train_model()

    model = saved_data["model"]

    feature_columns = saved_data["feature_columns"]

    categorical_columns = saved_data["categorical_columns"]

    numerical_columns = saved_data["numerical_columns"]

    accuracy = saved_data["accuracy"]

except Exception as error:

    st.error(f"Application error: {error}")

    st.info(
        "Check your dataset path, target column and model file."
    )

    st.stop()


# ============================================================
# 9. MODEL INFORMATION
# ============================================================

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Model",
    "Random Forest"
)

col2.metric(
    "Test Accuracy",
    f"{accuracy * 100:.2f}%"
)

col3.metric(
    "Dataset Records",
    f"{len(data):,}"
)

st.divider()


# ============================================================
# 10. CUSTOMER INPUT FORM
# ============================================================

st.subheader("Enter Customer Details")

st.write(
    "Provide the customer's details below to generate a prediction."
)

input_data = {}

with st.form("prediction_form"):

    columns = st.columns(2)

    for index, feature in enumerate(feature_columns):

        current_column = columns[index % 2]

        with current_column:

            if feature in categorical_columns:

                options = sorted(
                    data[feature]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                if not options:
                    options = ["Unknown"]

                input_data[feature] = st.selectbox(
                    feature,
                    options=options
                )

            else:

                values = pd.to_numeric(
                    data[feature],
                    errors="coerce"
                ).dropna()

                if values.empty:

                    input_data[feature] = st.number_input(
                        feature,
                        value=0.0
                    )

                else:

                    minimum = float(values.min())
                    maximum = float(values.max())
                    median = float(values.median())

                    input_data[feature] = st.number_input(
                        feature,
                        min_value=minimum,
                        max_value=maximum,
                        value=median
                    )

    submitted = st.form_submit_button(
        "Predict Default",
        use_container_width=True
    )


# ============================================================
# 11. PREDICTION RESULT
# ============================================================

if submitted:

    try:

        input_df = pd.DataFrame(
            [input_data],
            columns=feature_columns
        )

        # Match training data types
        for col in numerical_columns:
            input_df[col] = pd.to_numeric(
                input_df[col],
                errors="coerce"
            )

        for col in categorical_columns:
            input_df[col] = input_df[col].astype(str)

        prediction = int(
            model.predict(input_df)[0]
        )

        st.divider()

        st.subheader("Prediction Result")

        if prediction == 1:

            st.error(
                "⚠️ Customer is predicted to DEFAULT."
            )

        else:

            st.success(
                "✅ Customer is predicted NOT TO DEFAULT."
            )

        # Prediction probability
        probabilities = model.predict_proba(input_df)[0]

        classes = list(model.classes_)

        default_probability = float(
            probabilities[classes.index(1)]
        )

        non_default_probability = float(
            probabilities[classes.index(0)]
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Default Probability",
            f"{default_probability * 100:.2f}%"
        )

        col2.metric(
            "Non-Default Probability",
            f"{non_default_probability * 100:.2f}%"
        )

        st.write("Default probability")

        st.progress(default_probability)

    except Exception as error:

        st.error(
            f"Prediction error: {error}"
        )


# ============================================================
# 12. DATASET INFORMATION
# ============================================================

with st.expander("View Dataset Information"):

    st.write("Dataset Shape")

    st.write(data.shape)

    st.write("Dataset Columns")

    st.write(data.columns.tolist())

    st.write("Sample Records")

    st.dataframe(
        data.head(10),
        use_container_width=True
    )

    st.write("Target Distribution")

    st.bar_chart(
        data[TARGET_COLUMN].value_counts()
    )


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.caption(
    "Credit Card Default Prediction | Machine Learning Project"
)
