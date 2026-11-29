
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
import shutil
import time
import warnings
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

PARAMS_PATH = ROOT_DIR / "params.yaml"

X_TRAIN_PATH = ROOT_DIR / "data/processed/X_train.csv"
Y_TRAIN_PATH = ROOT_DIR / "data/processed/y_train.csv"

MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


# --------------------------------------------------
# LOAD PARAMETERS
# --------------------------------------------------

def load_params():

    import yaml

    with open(PARAMS_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


# --------------------------------------------------
# LOAD TRAINING DATA
# --------------------------------------------------

def load_data():

    X_train = pd.read_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH).squeeze()

    return X_train, y_train


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

def create_preprocessor(X):

    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

    return preprocessor


# --------------------------------------------------
# MODEL SEARCH SPACES
# --------------------------------------------------

def get_model_params(trial, model_name):

    if model_name == "LogisticRegression":

        return {
            "C": trial.suggest_float("C", 0.01, 10.0, log=True),
            "class_weight": trial.suggest_categorical(
                "class_weight", [None, "balanced"]
            ),
            "solver": "liblinear",
        }

    elif model_name == "RandomForest":

        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 50, 200
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 3, 20
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 10
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 5
            ),
            "class_weight": trial.suggest_categorical(
                "class_weight", [None, "balanced"]
            ),
        }

    elif model_name == "DecisionTree":

        return {
            "max_depth": trial.suggest_int(
                "max_depth", 3, 20
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 10
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 5
            ),
            "class_weight": trial.suggest_categorical(
                "class_weight", [None, "balanced"]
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

        return params

    elif model_name == "GaussianNB":

        return {
            "var_smoothing": trial.suggest_float(
                "var_smoothing", 1e-12, 1e-7, log=True
            )
        }

    elif model_name == "KNN":

        return {
            "n_neighbors": trial.suggest_int(
                "n_neighbors", 3, 15
            ),
            "weights": trial.suggest_categorical(
                "weights", ["uniform", "distance"]
            ),
            "p": trial.suggest_int("p", 1, 2),
        }

    elif model_name == "GradientBoosting":

        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 50, 200
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 2, 5
            ),
            "subsample": trial.suggest_float(
                "subsample", 0.7, 1.0
            ),
        }

    raise ValueError(f"Unknown model: {model_name}")


# --------------------------------------------------
# CREATE MODEL
# --------------------------------------------------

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

        if params.get("kernel") == "linear":

            linear_params = params.copy()
            linear_params.pop("kernel", None)

            return LinearSVC(
                **linear_params,
                random_state=random_state,
                max_iter=5000
            )

        return SVC(
            **params,
            probability=False,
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


# --------------------------------------------------
# BUILD PIPELINE
# --------------------------------------------------

def create_pipeline(model_name, params, X_train, random_state):

    preprocessor = create_preprocessor(X_train)

    model = create_model(
        model_name,
        params,
        random_state
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    return pipeline


# --------------------------------------------------
# MODEL EVALUATION OBJECTIVE
# --------------------------------------------------

def objective(
    trial,
    model_name,
    X_train,
    y_train,
    cv,
    random_state,
    max_accuracy_gap,
    gap_penalty_in_search,
    gap_penalty_weight,
):

    params = get_model_params(trial, model_name)

    pipeline = create_pipeline(
        model_name,
        params,
        X_train,
        random_state
    )

    scoring = {
        "accuracy": "accuracy",
    }

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=1,
        error_score="raise",
    )

    train_accuracy = float(
        np.mean(scores["train_accuracy"])
    )

    validation_accuracy = float(
        np.mean(scores["test_accuracy"])
    )

    accuracy_gap = (
        train_accuracy - validation_accuracy
    ) * 100

    trial.set_user_attr(
        "train_accuracy", train_accuracy
    )

    trial.set_user_attr(
        "validation_accuracy", validation_accuracy
    )

    trial.set_user_attr(
        "accuracy_gap_pct", accuracy_gap
    )

    trial.set_user_attr(
        "model_params", params
    )

    objective_score = validation_accuracy

    if gap_penalty_in_search and accuracy_gap > max_accuracy_gap:

        objective_score -= (
            gap_penalty_weight
            * (accuracy_gap - max_accuracy_gap)
            / 100
        )

    return objective_score


# --------------------------------------------------
# MEASURE MODEL PERFORMANCE
# --------------------------------------------------

def measure_model(
    pipeline,
    X_train,
    y_train,
    repeats,
    prediction_n_samples,
    prediction_repeats,
):

    training_times = []

    for _ in range(repeats):

        start_time = time.perf_counter()

        pipeline.fit(X_train, y_train)

        end_time = time.perf_counter()

        training_times.append(
            end_time - start_time
        )

    training_time = float(
        np.mean(training_times)
    )

    model_size_path = MODEL_DIR / "temp_model.pkl"

    joblib.dump(pipeline, model_size_path)

    model_size_mb = (
        model_size_path.stat().st_size
        / (1024 * 1024)
    )

    model_size_path.unlink(missing_ok=True)

    sample_size = min(
        prediction_n_samples,
        len(X_train)
    )

    prediction_data = X_train.iloc[:sample_size]

    prediction_times = []

    for _ in range(prediction_repeats):

        start_time = time.perf_counter()

        pipeline.predict(prediction_data)

        end_time = time.perf_counter()

        prediction_times.append(
            (end_time - start_time) * 1000
        )

    prediction_time_ms = float(
        np.mean(prediction_times)
    )

    predictions = pipeline.predict(X_train)

    training_accuracy = accuracy_score(
        y_train,
        predictions
    )

    return {
        "training_time_seconds": training_time,
        "prediction_time_ms": prediction_time_ms,
        "model_size_mb": model_size_mb,
        "training_accuracy": float(training_accuracy),
    }


# --------------------------------------------------
# RUN ONE MODEL EXPERIMENT
# --------------------------------------------------

def run_model_experiment(
    model_name,
    X_train,
    y_train,
    params,
):

    random_state = params["random_state"]

    cv_folds = params["cv_folds"]

    n_trials = params["n_trials"]

    selection_params = params["selection"]

    max_accuracy_gap = selection_params[
        "max_accuracy_gap_pct"
    ]

    gap_penalty_in_search = selection_params[
        "gap_penalty_in_search"
    ]

    gap_penalty_weight = selection_params[
        "gap_penalty_weight"
    ]

    experiment_name = (
        f"Credit_Card_Default_{model_name}"
    )

    mlflow.set_experiment(experiment_name)

    cv = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=random_state
    )

    study = optuna.create_study(
        direction="maximize",
        study_name=experiment_name
    )

    with mlflow.start_run(
        run_name=f"{model_name}_Optimization"
    ):

        mlflow.log_param("model_name", model_name)
        mlflow.log_param("n_trials", n_trials)
        mlflow.log_param("cv_folds", cv_folds)

        study.optimize(
            lambda trial: objective(
                trial,
                model_name,
                X_train,
                y_train,
                cv,
                random_state,
                max_accuracy_gap,
                gap_penalty_in_search,
                gap_penalty_weight,
            ),
            n_trials=n_trials,
            show_progress_bar=True,
        )

        best_params = study.best_trial.user_attrs[
            "model_params"
        ]

        best_pipeline = create_pipeline(
            model_name,
            best_params,
            X_train,
            random_state
        )

        measurement_params = params["measurement"]

        measurements = measure_model(
            best_pipeline,
            X_train,
            y_train,
            measurement_params["training_time_repeats"],
            measurement_params["prediction_n_samples"],
            measurement_params["prediction_repeats"],
        )

        cv_scores = cross_validate(
            best_pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="accuracy",
            return_train_score=True,
            n_jobs=1,
        )

        train_accuracy = float(
            np.mean(cv_scores["train_score"])
        )

        validation_accuracy = float(
            np.mean(cv_scores["test_score"])
        )

        accuracy_gap = (
            train_accuracy - validation_accuracy
        ) * 100

        measurements["train_accuracy_cv"] = train_accuracy
        measurements["validation_accuracy"] = validation_accuracy
        measurements["accuracy_gap_pct"] = accuracy_gap

        best_pipeline.fit(X_train, y_train)

        model_path = MODEL_DIR / f"{model_name}.pkl"

        joblib.dump(best_pipeline, model_path)

        mlflow.log_params(best_params)

        mlflow.log_metrics({
            "validation_accuracy": validation_accuracy,
            "train_accuracy_cv": train_accuracy,
            "accuracy_gap_pct": accuracy_gap,
            "training_time_seconds": measurements[
                "training_time_seconds"
            ],
            "prediction_time_ms": measurements[
                "prediction_time_ms"
            ],
            "model_size_mb": measurements[
                "model_size_mb"
            ],
        })

        mlflow.log_artifact(str(model_path))

        mlflow.log_dict(
            measurements,
            f"{model_name}_metrics.json"
        )

        result = {
            "model_name": model_name,
            "best_params": best_params,
            **measurements,
            "model_path": str(model_path),
        }

        print(f"\n{model_name} results:")
        print(json.dumps(result, indent=4))

        return result


# --------------------------------------------------
# MODEL SELECTION
# --------------------------------------------------

def select_champion(results, selection_params):

    max_gap = selection_params[
        "max_accuracy_gap_pct"
    ]

    accuracy_tolerance = selection_params[
        "accuracy_tolerance_pct"
    ]

    weights = selection_params["weights"]

    fallback = selection_params[
        "fallback_if_none_eligible"
    ]

    best_accuracy = max(
        result["validation_accuracy"]
        for result in results
    )

    accuracy_threshold = (
        best_accuracy - accuracy_tolerance / 100
    )

    eligible_models = [
        result
        for result in results
        if (
            result["accuracy_gap_pct"] <= max_gap
            and result["validation_accuracy"] >= accuracy_threshold
        )
    ]

    if not eligible_models:

        if fallback == "smallest_gap":

            champion = min(
                results,
                key=lambda result: result["accuracy_gap_pct"]
            )

            return champion

        champion = max(
            results,
            key=lambda result: result["validation_accuracy"]
        )

        return champion

    max_size = max(
        result["model_size_mb"]
        for result in eligible_models
    )

    max_training_time = max(
        result["training_time_seconds"]
        for result in eligible_models
    )

    max_prediction_time = max(
        result["prediction_time_ms"]
        for result in eligible_models
    )

    def normalized(value, maximum):

        if maximum == 0:
            return 0

        return value / maximum

    for result in eligible_models:

        score = (
            weights["model_size_mb"]
            * normalized(
                result["model_size_mb"],
                max_size
            )
            +
            weights["training_time_seconds"]
            * normalized(
                result["training_time_seconds"],
                max_training_time
            )
            +
            weights["prediction_time_ms"]
            * normalized(
                result["prediction_time_ms"],
                max_prediction_time
            )
        )

        result["selection_score"] = score

    champion = min(
        eligible_models,
        key=lambda result: result["selection_score"]
    )

    return champion


# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

def save_reports(results, champion):

    comparison_df = pd.DataFrame(results)

    comparison_path = (
        REPORT_DIR / "model_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    markdown_path = (
        REPORT_DIR / "model_comparison.md"
    )

    comparison_df.to_markdown(
        markdown_path,
        index=False
    )

    selection_report = {
        "champion_model": champion["model_name"],
        "champion_validation_accuracy": champion[
            "validation_accuracy"
        ],
        "champion_accuracy_gap_pct": champion[
            "accuracy_gap_pct"
        ],
        "champion_model_path": champion["model_path"],
        "all_models": results,
    }

    selection_path = (
        REPORT_DIR / "model_selection.json"
    )

    with open(
        selection_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            selection_report,
            file,
            indent=4
        )

    champion_source = Path(
        champion["model_path"]
    )

    champion_destination = (
        MODEL_DIR / "model.pkl"
    )

    shutil.copy2(
        champion_source,
        champion_destination
    )

    print("\nChampion model saved:")
    print(champion_destination)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nLoading parameters...")

    params = load_params()

    print("\nLoading training data...")

    X_train, y_train = load_data()

    print("Training data shape:", X_train.shape)
    print("Target shape:", y_train.shape)

    model_names = [
        "LogisticRegression",
        "RandomForest",
        "DecisionTree",
        "SVC",
        "GaussianNB",
        "KNN",
        "GradientBoosting",
    ]

    results = []

    for model_name in model_names:

        print("\n" + "=" * 60)
        print(f"Starting {model_name}")
        print("=" * 60)

        result = run_model_experiment(
            model_name,
            X_train,
            y_train,
            params
        )

        results.append(result)

    print("\nSelecting champion model...")

    champion = select_champion(
        results,
        params["selection"]
    )

    save_reports(
        results,
        champion
    )

    print("\n" + "=" * 60)
    print("MODEL BUILDING COMPLETED")
    print("=" * 60)

    print(
        "Champion model:",
        champion["model_name"]
    )

    print(
        "Validation accuracy:",
        champion["validation_accuracy"]
    )

    print(
        "Accuracy gap:",
        champion["accuracy_gap_pct"]
    )


if __name__ == "__main__":

    main()
