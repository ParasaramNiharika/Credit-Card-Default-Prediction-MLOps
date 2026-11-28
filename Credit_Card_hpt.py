
import os
import time
import joblib
import mlflow
import optuna
import numpy as np
import pandas as pd

from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = r"D:\Credit_Card_DP\Credit Card Defaulter Prediction.csv"

TARGET_COLUMN = "default"

TEST_SIZE = 0.30
RANDOM_STATE = 42

N_TRIALS = 10
N_SPLITS = 3

# UPDATED MLFLOW TRACKING CONFIGURATION
TRACKING_URI = "sqlite:///mlflow.db"

ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)

mlflow.set_tracking_uri(TRACKING_URI)


# ============================================================
# 2. MODEL ORDER
# ============================================================

model_names = [
    "LogisticRegression",
    "RandomForest",
    "DecisionTree",
    "SVC",
    "GaussianNB",
    "KNN",
    "GradientBoosting"
]


# ============================================================
# 3. EXPERIMENT MAPPING
# ============================================================

EXPERIMENT_MAPPING = {
    "LogisticRegression": "Logistic_Regression",
    "RandomForest": "Random_Forest",
    "DecisionTree": "Decision_Tree",
    "SVC": "SVC",
    "GaussianNB": "Gaussian_NB",
    "KNN": "KNN",
    "GradientBoosting": "Gradient_Boosting"
}


# ============================================================
# 4. MODEL ID MAPPING
# ============================================================

MODEL_ID_MAPPING = {
    "LogisticRegression": 0,
    "RandomForest": 1,
    "DecisionTree": 2,
    "SVC": 3,
    "GaussianNB": 4,
    "KNN": 5,
    "GradientBoosting": 6
}


# ============================================================
# 5. SCALER ID MAPPING
# ============================================================

SCALER_ID_MAPPING = {
    "StandardScaler": 0,
    "MinMaxScaler": 1
}


# ============================================================
# 6. LOAD DATASET
# ============================================================

print("\nLoading Credit Card Defaulter Dataset...")

df = pd.read_csv(DATA_PATH)

df.columns = df.columns.str.strip()

print("\nDataset loaded successfully.")
print("\nDataset shape:")
print(df.shape)

print("\nDataset columns:")
print(df.columns.tolist())

if TARGET_COLUMN not in df.columns:
    raise ValueError(
        f"Target column '{TARGET_COLUMN}' not found."
    )

df = df.dropna(subset=[TARGET_COLUMN]).copy()

target_values = df[TARGET_COLUMN].astype(str).str.strip().str.upper()

if set(target_values.unique()).issubset({"N", "Y"}):
    y = target_values.map({"N": 0, "Y": 1})
else:
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")

valid_rows = y.notna()

df = df.loc[valid_rows].copy()
y = y.loc[valid_rows].astype(int)

print("\nTarget distribution:")
print(y.value_counts())

print("\nTarget mapping:")
print("N = 0 (Non-defaulter)")
print("Y = 1 (Defaulter)")


# ============================================================
# 7. FEATURE PREPARATION
# ============================================================

drop_columns = [TARGET_COLUMN]

if "ID" in df.columns:
    drop_columns.append("ID")

X = df.drop(columns=drop_columns)

categorical_cols = [
    "SEX",
    "EDUCATION",
    "MARRIAGE"
]

categorical_cols = [
    col for col in categorical_cols
    if col in X.columns
]

numerical_cols = [
    col for col in X.columns
    if col not in categorical_cols
]

print("\nCategorical columns:")
print(categorical_cols)

print("\nNumerical columns:")
print(numerical_cols)


# ============================================================
# 8. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)


# ============================================================
# 9. ONE HOT ENCODER COMPATIBILITY
# ============================================================

try:
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )
except TypeError:
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse=False
    )


# ============================================================
# 10. PREPROCESSING FUNCTION
# ============================================================

def create_preprocessor(scaler_name):

    if scaler_name == "StandardScaler":
        scaler = StandardScaler()

    elif scaler_name == "MinMaxScaler":
        scaler = MinMaxScaler()

    else:
        raise ValueError("Unknown scaler")

    numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler)
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    transformers = []

    if numerical_cols:
        transformers.append(
            ("num", numerical_transformer, numerical_cols)
        )

    if categorical_cols:
        transformers.append(
            ("cat", categorical_transformer, categorical_cols)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    return preprocessor


# ============================================================
# 11. OPTUNA HYPERPARAMETER SUGGESTIONS
# ============================================================

def suggest_parameters(trial, model_name):

    params = {}

    params["scaler_type"] = trial.suggest_categorical(
        "scaler_type",
        ["StandardScaler", "MinMaxScaler"]
    )

    if model_name == "LogisticRegression":

        params["C"] = trial.suggest_float(
            "C", 0.01, 10.0, log=True
        )

        params["solver"] = trial.suggest_categorical(
            "solver",
            ["liblinear", "lbfgs"]
        )

        params["class_weight"] = trial.suggest_categorical(
            "class_weight",
            [None, "balanced"]
        )

    elif model_name == "RandomForest":

        params["n_estimators"] = trial.suggest_int(
            "n_estimators", 100, 300
        )

        params["max_depth"] = trial.suggest_categorical(
            "max_depth", [None, 5, 10, 15, 20, 25]
        )

        params["min_samples_split"] = trial.suggest_int(
            "min_samples_split", 2, 20
        )

        params["min_samples_leaf"] = trial.suggest_int(
            "min_samples_leaf", 1, 10
        )

        params["max_features"] = trial.suggest_categorical(
            "max_features", ["sqrt", "log2", None]
        )

    elif model_name == "DecisionTree":

        params["criterion"] = trial.suggest_categorical(
            "criterion",
            ["gini", "entropy", "log_loss"]
        )

        params["max_depth"] = trial.suggest_int(
            "max_depth", 2, 30
        )

        params["min_samples_split"] = trial.suggest_int(
            "min_samples_split", 2, 20
        )

        params["min_samples_leaf"] = trial.suggest_int(
            "min_samples_leaf", 1, 15
        )

        params["max_features"] = trial.suggest_categorical(
            "max_features", ["sqrt", "log2", None]
        )

    elif model_name == "SVC":

        params["C"] = trial.suggest_float(
            "C", 0.1, 10.0, log=True
        )

        params["kernel"] = trial.suggest_categorical(
            "kernel", ["linear", "rbf"]
        )

        params["class_weight"] = trial.suggest_categorical(
            "class_weight", [None, "balanced"]
        )

        if params["kernel"] == "rbf":
            params["gamma"] = trial.suggest_categorical(
                "gamma", ["scale", "auto"]
            )

    elif model_name == "GaussianNB":

        params["var_smoothing"] = trial.suggest_float(
            "var_smoothing",
            1e-12,
            1e-7,
            log=True
        )

    elif model_name == "KNN":

        params["n_neighbors"] = trial.suggest_int(
            "n_neighbors", 3, 25, step=2
        )

        params["weights"] = trial.suggest_categorical(
            "weights", ["uniform", "distance"]
        )

        params["p"] = trial.suggest_int(
            "p", 1, 3
        )

    elif model_name == "GradientBoosting":

        params["n_estimators"] = trial.suggest_int(
            "n_estimators", 50, 200
        )

        params["learning_rate"] = trial.suggest_float(
            "learning_rate", 0.01, 0.2, log=True
        )

        params["max_depth"] = trial.suggest_int(
            "max_depth", 1, 5
        )

        params["min_samples_split"] = trial.suggest_int(
            "min_samples_split", 2, 20
        )

        params["subsample"] = trial.suggest_float(
            "subsample", 0.7, 1.0
        )

    return params


# ============================================================
# 12. MODEL CREATION FUNCTION
# ============================================================

def create_model(model_name, params):

    if model_name == "LogisticRegression":

        return LogisticRegression(
            C=params["C"],
            solver=params["solver"],
            class_weight=params["class_weight"],
            max_iter=2000,
            random_state=RANDOM_STATE
        )

    elif model_name == "RandomForest":

        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    elif model_name == "DecisionTree":

        return DecisionTreeClassifier(
            criterion=params["criterion"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            random_state=RANDOM_STATE
        )

    elif model_name == "SVC":

        svc_params = {
            "C": params["C"],
            "kernel": params["kernel"],
            "class_weight": params["class_weight"],
            "random_state": RANDOM_STATE
        }

        if params["kernel"] == "rbf":
            svc_params["gamma"] = params["gamma"]

        return SVC(**svc_params)

    elif model_name == "GaussianNB":

        return GaussianNB(
            var_smoothing=params["var_smoothing"]
        )

    elif model_name == "KNN":

        return KNeighborsClassifier(
            n_neighbors=params["n_neighbors"],
            weights=params["weights"],
            p=params["p"],
            n_jobs=-1
        )

    elif model_name == "GradientBoosting":

        return GradientBoostingClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            subsample=params["subsample"],
            random_state=RANDOM_STATE
        )

    else:
        raise ValueError(
            f"Unknown model: {model_name}"
        )


# ============================================================
# 13. COMPLETE PIPELINE CREATION
# ============================================================

def create_pipeline(model_name, params):

    scaler_name = params["scaler_type"]

    preprocessor = create_preprocessor(scaler_name)

    model = create_model(model_name, params)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    return pipeline


# ============================================================
# 14. REQUIREMENTS FILE CREATION
# ============================================================

packages = [
    "numpy",
    "pandas",
    "scikit-learn",
    "mlflow",
    "optuna",
    "joblib"
]

requirements_path = ARTIFACT_DIR / "requirements.txt"

with open(requirements_path, "w") as file:

    for package in packages:

        try:
            package_version = version(package)
            file.write(
                f"{package}=={package_version}\n"
            )

        except PackageNotFoundError:
            file.write(f"{package}\n")

print("\nRequirements file created successfully.")


# ============================================================
# 15. OPTUNA AND MLFLOW MODEL TRAINING
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

all_results = []

best_overall_accuracy = -1
best_overall_model = None
best_overall_name = None


for model_name in model_names:

    print("\n")
    print("=" * 65)
    print(f"OPTIMIZING: {model_name}")
    print("=" * 65)

    experiment_name = EXPERIMENT_MAPPING[model_name]

    mlflow.set_experiment(experiment_name)

    # --------------------------------------------------------
    # OPTUNA OBJECTIVE
    # --------------------------------------------------------

    def objective(trial):

        params = suggest_parameters(
            trial,
            model_name
        )

        pipeline = create_pipeline(
            model_name,
            params
        )

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="accuracy",
            n_jobs=1
        )

        return float(np.mean(scores))

    # --------------------------------------------------------
    # OPTUNA STUDY
    # --------------------------------------------------------

    study = optuna.create_study(
        direction="maximize",
        study_name=f"{model_name}_optimization",
        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE
        )
    )

    tuning_start = time.perf_counter()

    study.optimize(
        objective,
        n_trials=N_TRIALS
    )

    tuning_time = time.perf_counter() - tuning_start

    best_params = study.best_params

    best_cv_accuracy = study.best_value

    print("\nBest parameters:")
    print(best_params)

    print("\nBest CV accuracy:")
    print(best_cv_accuracy)

    # --------------------------------------------------------
    # TRAIN BEST MODEL
    # --------------------------------------------------------

    best_pipeline = create_pipeline(
        model_name,
        best_params
    )

    train_start = time.perf_counter()

    best_pipeline.fit(
        X_train,
        y_train
    )

    train_time = time.perf_counter() - train_start

    # --------------------------------------------------------
    # TRAIN ACCURACY
    # --------------------------------------------------------

    train_predictions = best_pipeline.predict(X_train)

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

    # --------------------------------------------------------
    # TEST ACCURACY
    # --------------------------------------------------------

    test_start = time.perf_counter()

    test_predictions = best_pipeline.predict(X_test)

    test_time = time.perf_counter() - test_start

    test_accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    print("\nTraining Accuracy:", train_accuracy)
    print("Testing Accuracy:", test_accuracy)
    print("Training Time:", train_time)
    print("Testing Time:", test_time)

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model_folder = ARTIFACT_DIR / model_name

    model_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = model_folder / "model.pkl"

    joblib.dump(
        best_pipeline,
        model_path
    )

    model_size = model_path.stat().st_size

    print("Model Size:", model_size, "bytes")

    # --------------------------------------------------------
    # MODEL AND SCALER IDS
    # --------------------------------------------------------

    model_id = MODEL_ID_MAPPING[model_name]

    scaler_name = best_params["scaler_type"]

    scaler_id = SCALER_ID_MAPPING[scaler_name]

    # --------------------------------------------------------
    # MLFLOW LOGGING
    # --------------------------------------------------------

    with mlflow.start_run(
        run_name=f"{model_name}_Best_Model"
    ):

        mlflow.log_param("model_name", model_name)
        mlflow.log_param("scaler_name", scaler_name)

        for key, value in best_params.items():
            mlflow.log_param(key, str(value))

        # Required metrics
        mlflow.log_metric("model_id", model_id)
        mlflow.log_metric("scaler_id", scaler_id)

        mlflow.log_metric("train_time", train_time)
        mlflow.log_metric("test_time", test_time)
        mlflow.log_metric("model_size", model_size)

        mlflow.log_metric("train_accuracy", train_accuracy)
        mlflow.log_metric("test_accuracy", test_accuracy)

        # Additional metrics
        mlflow.log_metric("cv_accuracy", best_cv_accuracy)
        mlflow.log_metric("tuning_time", tuning_time)

        # Log model artifact
        mlflow.log_artifact(
            str(model_path),
            artifact_path="artifacts"
        )

        # Log requirements artifact
        mlflow.log_artifact(
            str(requirements_path),
            artifact_path="artifacts"
        )

        print("\nMLflow logging completed.")
        print("Experiment:", experiment_name)
        print("Model ID:", model_id)
        print("Scaler ID:", scaler_id)
        print("Artifacts: model.pkl and requirements.txt")

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    result = {
        "model_name": model_name,
        "model_id": model_id,
        "scaler_id": scaler_id,
        "cv_accuracy": best_cv_accuracy,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "train_time": train_time,
        "test_time": test_time,
        "model_size": model_size
    }

    all_results.append(result)

    # --------------------------------------------------------
    # SELECT BEST OVERALL MODEL
    # Based on CV accuracy
    # --------------------------------------------------------

    if best_cv_accuracy > best_overall_accuracy:

        best_overall_accuracy = best_cv_accuracy

        best_overall_model = best_pipeline

        best_overall_name = model_name

    print(f"\nCompleted: {model_name}")


# ============================================================
# 16. SAVE BEST OVERALL MODEL
# ============================================================

best_model_path = Path("best_model.pkl")

joblib.dump(
    best_overall_model,
    best_model_path
)

print("\n")
print("=" * 65)
print("BEST OVERALL MODEL")
print("=" * 65)

print("Best Model:", best_overall_name)
print("Best CV Accuracy:", best_overall_accuracy)
print("Saved as:", best_model_path)


# ============================================================
# 17. FINAL RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

print("\n")
print("=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

results_df.to_csv(
    "model_comparison_results.csv",
    index=False
)

print("\nResults saved to model_comparison_results.csv")


# ============================================================
# 18. FINAL COMPLETION MESSAGE
# ============================================================

print("\n")
print("=" * 65)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nSeven individual MLflow experiments:")

for model_name in model_names:
    print("-", EXPERIMENT_MAPPING[model_name])

print("\nRequired metrics logged:")
print(
    "model_id, scaler_id, train_time, test_time, "
    "model_size, train_accuracy, test_accuracy"
)

print("\nRequired artifacts logged:")
print("model.pkl")
print("requirements.txt")

print("\nBest overall model:", best_overall_name)

print("\nStart MLflow UI using:")
print("mlflow ui --backend-store-uri sqlite:///mlflow.db")

print("\nOpen http://127.0.0.1:5000")

print("\nALL TASKS COMPLETED!")
