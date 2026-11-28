
"""
Credit Card Default Prediction - Model Building and Champion Selection

Step 1: Tune and train seven models using Optuna + stratified CV.
Step 2: Measure model size, training time, prediction time,
        training accuracy, validation accuracy, and accuracy gap.
Step 3: Apply the configured champion-selection rules.
Step 4: Save the champion and write model-selection reports.

IMPORTANT:
- Uses only X_train.csv and y_train.csv.
- Does NOT load or evaluate the test set.
- Final test evaluation belongs in model_evaluation.py.
"""

from pathlib import Path
import json
import os
import shutil
import time
import warnings
from importlib.metadata import version, PackageNotFoundError

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
import yaml

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

X_TRAIN_PATH = Path("data/processed/X_train.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

SELECTION_PATH = REPORTS_DIR / "model_selection.json"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
COMPARISON_MD_PATH = REPORTS_DIR / "model_comparison.md"

TARGET = "default"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:///mlflow.db"
)

mlflow.set_tracking_uri(TRACKING_URI)


# ============================================================
# 2. MODEL ORDER
# ============================================================

MODEL_NAMES = [
    "LogisticRegression",
    "RandomForest",
    "DecisionTree",
    "SVC",
    "GaussianNB",
    "KNN",
    "GradientBoosting",
]

DISPLAY_NAMES = {
    "LogisticRegression": "Logistic Regression",
    "RandomForest": "Random Forest",
    "DecisionTree": "Decision Tree",
    "SVC": "SVC",
    "GaussianNB": "Gaussian NB",
    "KNN": "KNN",
    "GradientBoosting": "Gradient Boosting",
}

EXPERIMENT_MAPPING = {
    "LogisticRegression": "Logistic_Regression",
    "RandomForest": "Random_Forest",
    "DecisionTree": "Decision_Tree",
    "SVC": "SVC",
    "GaussianNB": "Gaussian_NB",
    "KNN": "KNN",
    "GradientBoosting": "Gradient_Boosting",
}


# ============================================================
# 3. COLUMN CONFIGURATION
# ============================================================

CATEGORICAL_COLUMNS = [
    "SEX",
    "EDUCATION",
    "MARRIAGE",
]


# ============================================================
# 4. ONE-HOT ENCODER COMPATIBILITY
# ============================================================

def create_one_hot_encoder():
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False
        )


# ============================================================
# 5. PREPROCESSING
# ============================================================

def create_preprocessor(scaler_type, numerical_cols, categorical_cols):

    if scaler_type == "standard":
        scaler = StandardScaler()

    elif scaler_type == "minmax":
        scaler = MinMaxScaler()

    else:
        raise ValueError(f"Unknown scaler: {scaler_type}")

    transformers = []

    if numerical_cols:
        numerical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", scaler),
            ]
        )

        transformers.append(
            ("num", numerical_pipeline, numerical_cols)
        )

    if categorical_cols:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    create_one_hot_encoder()
                ),
            ]
        )

        transformers.append(
            ("cat", categorical_pipeline, categorical_cols)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


# ============================================================
# 6. OPTUNA HYPERPARAMETER SEARCH
# ============================================================

def suggest_params(model_name, trial):

    scaler_type = trial.suggest_categorical(
        "scaler_type",
        ["standard", "minmax"]
    )

    if model_name == "LogisticRegression":

        params = {
            "C": trial.suggest_float(
                "C", 0.01, 10.0, log=True
            ),
            "solver": trial.suggest_categorical(
                "solver", ["liblinear", "lbfgs"]
            ),
            "class_weight": trial.suggest_categorical(
                "class_weight", [None, "balanced"]
            ),
        }

    elif model_name == "RandomForest":

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 300
            ),
            "max_depth": trial.suggest_categorical(
                "max_depth", [None, 5, 10, 15, 20, 25]
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", "log2", None]
            ),
        }

    elif model_name == "DecisionTree":

        params = {
            "criterion": trial.suggest_categorical(
                "criterion", ["gini", "entropy"]
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 2, 30
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 15
            ),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", "log2", None]
            ),
        }

    elif model_name == "SVC":

        kernel = trial.suggest_categorical(
            "kernel", ["linear", "rbf"]
        )

        params = {
            "C": trial.suggest_float(
                "C", 0.1, 10.0, log=True
            ),
            "kernel": kernel,
            "class_weight": trial.suggest_categorical(
                "class_weight", [None, "balanced"]
            ),
        }

        if kernel == "rbf":
            params["gamma"] = trial.suggest_categorical(
                "gamma", ["scale", "auto"]
            )

    elif model_name == "GaussianNB":

        params = {
            "var_smoothing": trial.suggest_float(
                "var_smoothing",
                1e-12,
                1e-7,
                log=True
            )
        }

    elif model_name == "KNN":

        params = {
            "n_neighbors": trial.suggest_int(
                "n_neighbors", 3, 25, step=2
            ),
            "weights": trial.suggest_categorical(
                "weights", ["uniform", "distance"]
            ),
            "p": trial.suggest_int(
                "p", 1, 3
            ),
        }

    elif model_name == "GradientBoosting":

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 50, 200
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 1, 5
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "subsample": trial.suggest_float(
                "subsample", 0.7, 1.0
            ),
        }

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return scaler_type, params


# ============================================================
# 7. MODEL CREATION
# ============================================================

def create_model(model_name, params, random_state):

    if model_name == "LogisticRegression":

        return LogisticRegression(
            **params,
            max_iter=2000,
            random_state=random_state
        )

    elif model_name == "RandomForest":

        return RandomForestClassifier(
            **params,
            random_state=random_state,
            n_jobs=-1
        )

    elif model_name == "DecisionTree":

        return DecisionTreeClassifier(
            **params,
            random_state=random_state
        )

    elif model_name == "SVC":

        return SVC(
            **params,
            probability=True,
            random_state=random_state
        )

    elif model_name == "GaussianNB":

        return GaussianNB(**params)

    elif model_name == "KNN":

        return KNeighborsClassifier(
            **params,
            n_jobs=-1
        )

    elif model_name == "GradientBoosting":

        return GradientBoostingClassifier(
            **params,
            random_state=random_state
        )

    raise ValueError(f"Unknown model: {model_name}")


# ============================================================
# 8. COMPLETE PIPELINE
# ============================================================

def build_pipeline(
    model_name,
    params,
    scaler_type,
    numerical_cols,
    categorical_cols,
    random_state
):

    preprocessor = create_preprocessor(
        scaler_type,
        numerical_cols,
        categorical_cols
    )

    estimator = create_model(
        model_name,
        params,
        random_state
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )


# ============================================================
# 9. TRAINING TIME MEASUREMENT
# ============================================================

def fit_with_timing(
    model_name,
    params,
    scaler_type,
    X,
    y,
    numerical_cols,
    categorical_cols,
    repeats,
    random_state
):

    times = []
    pipeline = None

    for _ in range(max(1, repeats)):

        pipeline = build_pipeline(
            model_name,
            params,
            scaler_type,
            numerical_cols,
            categorical_cols,
            random_state
        )

        start = time.perf_counter()

        pipeline.fit(X, y)

        times.append(
            time.perf_counter() - start
        )

    return pipeline, float(np.median(times))


# ============================================================
# 10. PREDICTION TIME MEASUREMENT
# ============================================================

def measure_prediction_ms(
    model,
    X,
    n_samples,
    repeats,
    seed
):

    sample = X.sample(
        n=min(n_samples, len(X)),
        random_state=seed
    )

    rows = [
        sample.iloc[[i]]
        for i in range(len(sample))
    ]

    # Warm-up
    for row in rows[:3]:
        model.predict(row)

    per_repeat_ms = []

    for _ in range(max(1, repeats)):

        start = time.perf_counter()

        for row in rows:
            model.predict(row)

        elapsed = time.perf_counter() - start

        per_repeat_ms.append(
            elapsed / len(rows) * 1000.0
        )

    return float(np.median(per_repeat_ms))


# ============================================================
# 11. MODEL SIZE
# ============================================================

def file_size_mb(path):

    return os.path.getsize(path) / (1024 * 1024)


# ============================================================
# 12. NORMALIZATION FOR SELECTION
# ============================================================

def normalize(values):

    low = min(values.values())
    high = max(values.values())

    if high - low < 1e-12:
        return {
            key: 0.0
            for key in values
        }

    return {
        key: (value - low) / (high - low)
        for key, value in values.items()
    }


# ============================================================
# 13. CHAMPION SELECTION
# ============================================================

def select_champion(results, config):

    gap_limit = float(
        config["max_accuracy_gap_pct"]
    )

    tolerance = float(
        config["accuracy_tolerance_pct"]
    )

    weights = config["weights"]

    # Rule 1: accuracy gap must be strictly below threshold.
    for result in results.values():

        result["eligible"] = bool(
            result["accuracy_gap_pct"] < gap_limit
        )

    eligible = {
        name: result
        for name, result in results.items()
        if result["eligible"]
    }

    fallback_used = False

    if not eligible:

        fallback_mode = config.get(
            "fallback_if_none_eligible",
            "smallest_gap"
        )

        if fallback_mode == "error":
            raise RuntimeError(
                f"No model has an accuracy gap strictly below "
                f"{gap_limit}%."
            )

        warnings.warn(
            "No model met the accuracy-gap rule. "
            "Selecting from models with the smallest gap."
        )

        fallback_used = True
        eligible = dict(results)

    # Rule 2: validation accuracy.
    best_validation = max(
        result["validation_accuracy_pct"]
        for result in eligible.values()
    )

    if fallback_used:

        smallest_gap = min(
            result["accuracy_gap_pct"]
            for result in eligible.values()
        )

        finalists = {
            name: result
            for name, result in eligible.items()
            if abs(
                result["accuracy_gap_pct"] - smallest_gap
            ) < 1e-9
        }

    else:

        finalists = {
            name: result
            for name, result in eligible.items()
            if (
                best_validation
                - result["validation_accuracy_pct"]
            ) <= tolerance + 1e-9
        }

    # Rules 3, 4 and 5: smaller model and faster execution.
    norm_size = normalize({
        name: result["model_size_mb"]
        for name, result in finalists.items()
    })

    norm_train = normalize({
        name: result["training_time_seconds"]
        for name, result in finalists.items()
    })

    norm_prediction = normalize({
        name: result["prediction_time_ms"]
        for name, result in finalists.items()
    })

    for name, result in finalists.items():

        result["selection_cost"] = float(
            weights["model_size_mb"] * norm_size[name]
            + weights["training_time_seconds"] * norm_train[name]
            + weights["prediction_time_ms"] * norm_prediction[name]
        )

    # Lowest cost wins. Ties are resolved by validation accuracy.
    ranked = sorted(
        finalists,
        key=lambda name: (
            round(finalists[name]["selection_cost"], 12),
            -finalists[name]["validation_accuracy_pct"],
            name
        )
    )

    champion = ranked[0]

    for name, result in results.items():

        if name == champion:
            result["status"] = "champion"

        elif name in finalists:
            result["status"] = "finalist_runner_up"

        elif result["eligible"]:
            result["status"] = (
                "eligible_but_below_accuracy_tolerance"
            )

        else:
            result["status"] = (
                f"rejected_accuracy_gap_ge_{gap_limit}"
            )

    for rank, name in enumerate(ranked, start=1):
        results[name]["finalist_rank"] = rank

    explanation = (
        f"{DISPLAY_NAMES[champion]} selected. "
        f"{'Fallback used because no model met the accuracy-gap rule. ' if fallback_used else f'Passed the accuracy-gap rule (< {gap_limit}%). '}"
        f"{len(finalists)} finalist(s) were within {tolerance} "
        f"percentage points of the best validation accuracy. "
        "The lowest weighted size, training-time and prediction-time "
        "cost won."
    )

    return champion, explanation, fallback_used, ranked


# ============================================================
# 14. COMPARISON REPORTS
# ============================================================

def write_comparison_reports(results, champion):

    rows = []

    for name in MODEL_NAMES:

        result = results[name]

        rows.append({
            "Model": DISPLAY_NAMES[name],
            "Size MB": round(result["model_size_mb"], 4),
            "Train time s": round(
                result["training_time_seconds"], 4
            ),
            "Predict ms": round(
                result["prediction_time_ms"], 4
            ),
            "Train acc %": round(
                result["training_accuracy_pct"], 2
            ),
            "Validation acc %": round(
                result["validation_accuracy_pct"], 2
            ),
            "Gap pp": round(
                result["accuracy_gap_pct"], 2
            ),
            "Eligible": (
                "Yes" if result["eligible"] else "No"
            ),
            "Status": result["status"],
        })

    comparison_df = pd.DataFrame(rows)

    comparison_df.to_csv(
        COMPARISON_CSV_PATH,
        index=False
    )

    header = (
        "| " + " | ".join(comparison_df.columns) + " |"
    )

    separator = (
        "|" + "|".join(
            ["---"] * len(comparison_df.columns)
        ) + "|"
    )

    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in comparison_df.values
    ]

    markdown = "\n".join([
        "# Credit Card Default - Model Comparison",
        "",
        header,
        separator,
        *body,
        "",
        f"**Champion:** {DISPLAY_NAMES[champion]}",
        "",
    ])

    COMPARISON_MD_PATH.write_text(
        markdown,
        encoding="utf-8"
    )

    return comparison_df


# ============================================================
# 15. MAIN FUNCTION
# ============================================================

def main():

    # --------------------------------------------------------
    # Load configuration
    # --------------------------------------------------------

    with open(
        "params.yaml",
        "r",
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    selection_config = config["selection"]
    measurement_config = config["measurement"]

    gap_limit = float(
        selection_config["max_accuracy_gap_pct"]
    )

    use_penalty = bool(
        selection_config.get(
            "gap_penalty_in_search",
            True
        )
    )

    penalty_weight = float(
        selection_config.get(
            "gap_penalty_weight",
            1.0
        )
    )

    random_state = int(config["random_state"])
    cv_folds = int(config["cv_folds"])
    n_trials = int(config["n_trials"])

    # --------------------------------------------------------
    # Load training data ONLY
    # --------------------------------------------------------

    if not X_TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training features not found: {X_TRAIN_PATH}"
        )

    if not Y_TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training target not found: {Y_TRAIN_PATH}"
        )

    X_train = pd.read_csv(X_TRAIN_PATH)

    y_train_df = pd.read_csv(Y_TRAIN_PATH)

    if TARGET not in y_train_df.columns:
        raise ValueError(
            f"Target column '{TARGET}' not found in {Y_TRAIN_PATH}"
        )

    y_train = pd.to_numeric(
        y_train_df[TARGET],
        errors="raise"
    ).astype(int)

    if set(y_train.unique()) != {0, 1}:
        raise ValueError(
            "The target column must contain both classes 0 and 1."
        )

    if len(X_train) != len(y_train):
        raise ValueError(
            "X_train and y_train have different row counts."
        )

    if X_train.empty:
        raise ValueError("Training data is empty.")

    # Identify feature types.
    categorical_cols = [
        column
        for column in CATEGORICAL_COLUMNS
        if column in X_train.columns
    ]

    numerical_cols = [
        column
        for column in X_train.columns
        if column not in categorical_cols
    ]

    # Ensure categorical values are strings.
    for column in categorical_cols:
        X_train[column] = X_train[column].apply(
            lambda value: (
                str(value) if pd.notna(value) else np.nan
            )
        )

    # Ensure numerical features are numeric.
    for column in numerical_cols:
        X_train[column] = pd.to_numeric(
            X_train[column],
            errors="coerce"
        )

    if not numerical_cols and not categorical_cols:
        raise ValueError("No usable feature columns were found.")

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nTraining data loaded successfully.")
    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)
    print("Categorical columns:", categorical_cols)
    print("Numerical columns:", numerical_cols)
    print("\nTarget distribution:")
    print(y_train.value_counts())

    # --------------------------------------------------------
    # MLflow configuration
    # --------------------------------------------------------

    results = {}

    # --------------------------------------------------------
    # Step 1 + Step 2: train and measure all seven models
    # --------------------------------------------------------

    for model_name in MODEL_NAMES:

        print("\n" + "=" * 65)
        print(f"OPTIMIZING: {model_name}")
        print("=" * 65)

        mlflow.set_experiment(
            EXPERIMENT_MAPPING[model_name]
        )

        with mlflow.start_run(
            run_name=f"{model_name}_Champion_Search"
        ):

            mlflow.log_param("model_name", model_name)
            mlflow.log_param("n_trials", n_trials)
            mlflow.log_param("cv_folds", cv_folds)
            mlflow.log_param("random_state", random_state)
            mlflow.log_param(
                "max_accuracy_gap_pct",
                gap_limit
            )

            # ------------------------------------------------
            # Optuna objective
            # ------------------------------------------------

            def objective(trial):

                scaler_type, model_params = suggest_params(
                    model_name,
                    trial
                )

                candidate = build_pipeline(
                    model_name,
                    model_params,
                    scaler_type,
                    numerical_cols,
                    categorical_cols,
                    random_state
                )

                cv = StratifiedKFold(
                    n_splits=cv_folds,
                    shuffle=True,
                    random_state=random_state
                )

                cv_result = cross_validate(
                    candidate,
                    X_train,
                    y_train,
                    scoring="accuracy",
                    cv=cv,
                    n_jobs=1,
                    return_train_score=True
                )

                validation_accuracy = float(
                    cv_result["test_score"].mean()
                )

                cv_training_accuracy = float(
                    cv_result["train_score"].mean()
                )

                cv_gap_pct = (
                    cv_training_accuracy - validation_accuracy
                ) * 100.0

                objective_value = validation_accuracy

                # Penalize configurations with a large CV gap.
                if use_penalty and cv_gap_pct >= gap_limit:

                    objective_value -= (
                        penalty_weight
                        * (cv_gap_pct - gap_limit + 1.0)
                        / 100.0
                    )

                trial.set_user_attr(
                    "cv_validation_accuracy",
                    validation_accuracy
                )

                trial.set_user_attr(
                    "cv_training_accuracy",
                    cv_training_accuracy
                )

                trial.set_user_attr(
                    "cv_gap_pct",
                    cv_gap_pct
                )

                # Nested MLflow run for each Optuna trial.
                with mlflow.start_run(
                    run_name=f"{model_name}_trial_{trial.number}",
                    nested=True
                ):

                    mlflow.log_param(
                        "scaler_type",
                        scaler_type
                    )

                    mlflow.log_params({
                        key: str(value)
                        for key, value in model_params.items()
                    })

                    mlflow.log_metric(
                        "cv_accuracy",
                        validation_accuracy
                    )

                    mlflow.log_metric(
                        "cv_train_accuracy",
                        cv_training_accuracy
                    )

                    mlflow.log_metric(
                        "cv_gap_pct",
                        cv_gap_pct
                    )

                    mlflow.log_metric(
                        "objective_value",
                        float(objective_value)
                    )

                return float(objective_value)

            # ------------------------------------------------
            # Run Optuna
            # ------------------------------------------------

            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(
                    seed=random_state
                )
            )

            search_start = time.perf_counter()

            study.optimize(
                objective,
                n_trials=n_trials
            )

            search_time = (
                time.perf_counter() - search_start
            )

            best_scaler = study.best_params["scaler_type"]

            best_model_params = {
                key: value
                for key, value in study.best_params.items()
                if key != "scaler_type"
            }

            best_cv_accuracy = float(
                study.best_trial.user_attrs[
                    "cv_validation_accuracy"
                ]
            )

            print("\nBest parameters:")
            print(study.best_params)

            print(
                f"Best CV validation accuracy: "
                f"{best_cv_accuracy * 100:.2f}%"
            )

            # ------------------------------------------------
            # Fit final model using the complete training data
            # ------------------------------------------------

            final_pipeline, training_time = fit_with_timing(
                model_name,
                best_model_params,
                best_scaler,
                X_train,
                y_train,
                numerical_cols,
                categorical_cols,
                int(
                    measurement_config[
                        "training_time_repeats"
                    ]
                ),
                random_state
            )

            # ------------------------------------------------
            # Save model
            # ------------------------------------------------

            model_path = MODELS_DIR / f"{model_name}.pkl"

            joblib.dump(
                final_pipeline,
                model_path
            )

            model_size_mb = file_size_mb(model_path)

            # ------------------------------------------------
            # Training accuracy
            # ------------------------------------------------

            train_predictions = final_pipeline.predict(
                X_train
            )

            training_accuracy_pct = (
                accuracy_score(
                    y_train,
                    train_predictions
                ) * 100.0
            )

            # Validation accuracy is stratified CV accuracy.
            validation_accuracy_pct = (
                best_cv_accuracy * 100.0
            )

            accuracy_gap_pct = (
                training_accuracy_pct
                - validation_accuracy_pct
            )

            # ------------------------------------------------
            # Prediction time
            # ------------------------------------------------

            prediction_time_ms = measure_prediction_ms(
                final_pipeline,
                X_train,
                int(
                    measurement_config[
                        "prediction_n_samples"
                    ]
                ),
                int(
                    measurement_config[
                        "prediction_repeats"
                    ]
                ),
                random_state
            )

            # ------------------------------------------------
            # Log final metrics to MLflow
            # ------------------------------------------------

            mlflow.log_params({
                f"best_{key}": str(value)
                for key, value in study.best_params.items()
            })

            mlflow.log_metrics({
                "best_cv_accuracy": best_cv_accuracy,
                "training_accuracy_pct": training_accuracy_pct,
                "validation_accuracy_pct": validation_accuracy_pct,
                "accuracy_gap_pct": accuracy_gap_pct,
                "model_size_mb": model_size_mb,
                "training_time_seconds": training_time,
                "prediction_time_ms": prediction_time_ms,
                "search_time_seconds": float(search_time),
            })

            mlflow.log_artifact(
                str(model_path),
                artifact_path="models"
            )

            # ------------------------------------------------
            # Store results
            # ------------------------------------------------

            results[model_name] = {
                "best_params": {
                    key: value
                    for key, value in study.best_params.items()
                },
                "model_size_mb": float(model_size_mb),
                "training_time_seconds": float(training_time),
                "prediction_time_ms": float(prediction_time_ms),
                "training_accuracy_pct": float(training_accuracy_pct),
                "validation_accuracy_pct": float(validation_accuracy_pct),
                "accuracy_gap_pct": float(accuracy_gap_pct),
                "search_time_seconds": float(search_time),
                "model_path": model_path.as_posix(),
            }

            print(
                f"\n{model_name} results:"
                f"\n  Model size: {model_size_mb:.4f} MB"
                f"\n  Training time: {training_time:.4f} seconds"
                f"\n  Prediction time: {prediction_time_ms:.4f} ms"
                f"\n  Training accuracy: {training_accuracy_pct:.2f}%"
                f"\n  Validation accuracy: {validation_accuracy_pct:.2f}%"
                f"\n  Accuracy gap: {accuracy_gap_pct:.2f} pp"
            )

    # --------------------------------------------------------
    # Step 3 + Step 4: select champion
    # --------------------------------------------------------

    champion, explanation, fallback_used, ranked = (
        select_champion(
            results,
            selection_config
        )
    )

    champion_path = MODELS_DIR / "model.pkl"

    shutil.copy2(
        MODELS_DIR / f"{champion}.pkl",
        champion_path
    )

    # --------------------------------------------------------
    # Write comparison reports
    # --------------------------------------------------------

    comparison_df = write_comparison_reports(
        results,
        champion
    )

    # --------------------------------------------------------
    # Write model_selection.json
    # --------------------------------------------------------

    selection_report = {
        "project": "Credit Card Default Prediction",
        "selection_method": "Automated Multi-Criteria Champion Selection",
        "target_column": TARGET,
        "test_set_used": False,
        "champion": {
            "model_name": champion,
            "display_name": DISPLAY_NAMES[champion],
            "model_path": champion_path.as_posix(),
            "best_cv_accuracy": (
                results[champion]["validation_accuracy_pct"] / 100.0
            ),
            "validation_accuracy_pct": (
                results[champion]["validation_accuracy_pct"]
            ),
            "training_accuracy_pct": (
                results[champion]["training_accuracy_pct"]
            ),
            "accuracy_gap_pct": (
                results[champion]["accuracy_gap_pct"]
            ),
            "model_size_mb": (
                results[champion]["model_size_mb"]
            ),
            "training_time_seconds": (
                results[champion]["training_time_seconds"]
            ),
            "prediction_time_ms": (
                results[champion]["prediction_time_ms"]
            ),
        },
        "selection": {
            "explanation": explanation,
            "fallback_used": fallback_used,
            "max_accuracy_gap_pct": float(
                selection_config["max_accuracy_gap_pct"]
            ),
            "accuracy_tolerance_pct": float(
                selection_config["accuracy_tolerance_pct"]
            ),
            "weights": selection_config["weights"],
            "finalist_ranking": ranked,
        },
        "models": results,
    }

    with open(
        SELECTION_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            selection_report,
            file,
            indent=4,
            default=str
        )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    print(comparison_df.to_string(index=False))

    print("\n" + "=" * 70)
    print("CHAMPION MODEL")
    print("=" * 70)

    print("Champion:", DISPLAY_NAMES[champion])
    print("Selection explanation:", explanation)
    print("Saved model:", champion_path)
    print("Selection report:", SELECTION_PATH)
    print("CSV report:", COMPARISON_CSV_PATH)
    print("Markdown report:", COMPARISON_MD_PATH)

    print("\nMLflow experiments:")

    for model_name in MODEL_NAMES:
        print("-", EXPERIMENT_MAPPING[model_name])

    print("\nModel building completed successfully.")
    print("The test set was not loaded or evaluated.")


if __name__ == "__main__":
    main()
