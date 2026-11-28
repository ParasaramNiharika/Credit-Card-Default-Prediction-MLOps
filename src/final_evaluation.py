"""
Final evaluation of the automatically selected champion on the untouched
test set.

The champion is selected in the model-building stage using the highest
cross-validation accuracy.

Test metrics for the other models are reported for comparison only.
Test-set results are never used to change the champion.
"""

from pathlib import Path
import json

import joblib
import mlflow
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")

MODEL_RESULTS_PATH = Path("model_comparison_results.csv")
CHAMPION_MODEL_PATH = Path("best_model.pkl")

ARTIFACT_DIR = Path("artifacts")
REPORT_DIR = Path("reports")

COMPARISON_CSV_PATH = REPORT_DIR / "model_comparison.csv"
METRICS_PATH = REPORT_DIR / "metrics.json"
DETAILS_PATH = REPORT_DIR / "evaluation_details.json"

TARGET = "default"

TRACKING_URI = "sqlite:///mlflow.db"
EVALUATION_EXPERIMENT = "Credit_Card_Default_Evaluation"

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


# ============================================================
# 3. EVALUATION FUNCTION
# ============================================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    return {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "precision_macro": float(
            precision_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )
        ),

        "recall_macro": float(
            recall_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )
        ),

        "f1_macro": float(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )
        ),
    }


# ============================================================
# 4. CLASSIFICATION REPORT FUNCTION
# ============================================================

def detailed_report(model, X_test, y_test):

    predictions = model.predict(X_test)

    return classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )


# ============================================================
# 5. MAIN FUNCTION
# ============================================================

def main():

    print("\nLoading test dataset...")

    # --------------------------------------------------------
    # LOAD TEST DATA
    # --------------------------------------------------------

    if not X_TEST_PATH.exists():
        raise FileNotFoundError(
            f"Test features not found: {X_TEST_PATH}"
        )

    if not Y_TEST_PATH.exists():
        raise FileNotFoundError(
            f"Test target not found: {Y_TEST_PATH}"
        )

    X_test = pd.read_csv(X_TEST_PATH)

    y_test = pd.read_csv(Y_TEST_PATH)[TARGET]

    y_test = pd.to_numeric(
        y_test,
        errors="raise"
    ).astype(int)

    print("Test data loaded successfully.")

    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)


    # --------------------------------------------------------
    # LOAD MODEL BUILDING RESULTS
    # --------------------------------------------------------

    if not MODEL_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Model comparison results not found: "
            f"{MODEL_RESULTS_PATH}"
        )

    results_df = pd.read_csv(MODEL_RESULTS_PATH)

    required_columns = [
        "model_name",
        "cv_accuracy",
        "train_accuracy",
        "test_accuracy",
        "train_time",
        "test_time",
        "model_size",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in results_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in model results: {missing_columns}"
        )


    # --------------------------------------------------------
    # IDENTIFY CHAMPION USING CV ACCURACY
    # --------------------------------------------------------

    champion_row = results_df.loc[
        results_df["cv_accuracy"].idxmax()
    ]

    champion_name = champion_row["model_name"]

    champion_cv_accuracy = float(
        champion_row["cv_accuracy"]
    )

    print("\nChampion selected using CV accuracy:")
    print("Champion:", champion_name)
    print("CV Accuracy:", champion_cv_accuracy)


    # --------------------------------------------------------
    # LOAD CHAMPION MODEL
    # --------------------------------------------------------

    if not CHAMPION_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Champion model not found: {CHAMPION_MODEL_PATH}"
        )

    champion = joblib.load(CHAMPION_MODEL_PATH)

    print("\nChampion model loaded successfully.")


    # --------------------------------------------------------
    # EVALUATE ALL SEVEN MODELS
    # --------------------------------------------------------

    print("\nEvaluating all models on untouched test data...")

    all_results = {}

    comparison_rows = []

    for model_name in MODEL_NAMES:

        print(f"\nEvaluating: {model_name}")

        model_path = (
            ARTIFACT_DIR
            / model_name
            / "model.pkl"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        model = joblib.load(model_path)

        test_metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        all_results[model_name] = test_metrics

        # Original training metrics from model building
        original_row = results_df.loc[
            results_df["model_name"] == model_name
        ].iloc[0]

        comparison_rows.append({
            "model_name": model_name,

            "cv_accuracy": float(
                original_row["cv_accuracy"]
            ),

            "train_accuracy": float(
                original_row["train_accuracy"]
            ),

            "test_accuracy": test_metrics["accuracy"],

            "precision_macro": test_metrics["precision_macro"],

            "recall_macro": test_metrics["recall_macro"],

            "f1_macro": test_metrics["f1_macro"],

            "train_time": float(
                original_row["train_time"]
            ),

            "test_time": float(
                original_row["test_time"]
            ),

            "model_size": float(
                original_row["model_size"]
            ),
        })

        print("Test Accuracy:", test_metrics["accuracy"])
        print("Test F1 Macro:", test_metrics["f1_macro"])


    # --------------------------------------------------------
    # FINAL CHAMPION EVALUATION
    # --------------------------------------------------------

    print("\nPerforming final champion evaluation...")

    champion_metrics = evaluate_model(
        champion,
        X_test,
        y_test
    )

    champion_report = detailed_report(
        champion,
        X_test,
        y_test
    )

    test_acc_pct = (
        champion_metrics["accuracy"] * 100.0
    )


    # --------------------------------------------------------
    # CREATE COMPARISON CSV
    # --------------------------------------------------------

    comparison_df = pd.DataFrame(comparison_rows)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison_df.to_csv(
        COMPARISON_CSV_PATH,
        index=False
    )

    print("\nModel comparison saved:")
    print(COMPARISON_CSV_PATH)


    # --------------------------------------------------------
    # CREATE METRICS JSON
    # --------------------------------------------------------

    metrics = {

        "accuracy": champion_metrics["accuracy"],

        "precision_macro": champion_metrics["precision_macro"],

        "recall_macro": champion_metrics["recall_macro"],

        "f1_macro": champion_metrics["f1_macro"],

        "champion_cv_accuracy": champion_cv_accuracy,

        "champion_training_accuracy": float(
            champion_row["train_accuracy"]
        ),

        "champion_training_time_seconds": float(
            champion_row["train_time"]
        ),

        "champion_prediction_time_seconds": float(
            champion_row["test_time"]
        ),

        "champion_model_size_bytes": float(
            champion_row["model_size"]
        ),

        "test_vs_cv_gap_percentage_points": (
            champion_cv_accuracy - champion_metrics["accuracy"]
        ) * 100.0,
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\nMetrics saved:")
    print(METRICS_PATH)


    # --------------------------------------------------------
    # CREATE EVALUATION DETAILS JSON
    # --------------------------------------------------------

    details = {

        "champion_model": champion_name,

        "selection_basis": (
            "Highest cross-validation accuracy from the "
            "model-building stage. Test metrics are used "
            "only for final evaluation and comparison."
        ),

        "champion_cv_accuracy": champion_cv_accuracy,

        "all_models_test_metrics": all_results,

        "champion_classification_report": champion_report,

        "model_comparison": comparison_rows,
    }

    with open(
        DETAILS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            details,
            file,
            indent=4
        )

    print("\nEvaluation details saved:")
    print(DETAILS_PATH)


    # --------------------------------------------------------
    # MLFLOW EVALUATION LOGGING
    # --------------------------------------------------------

    mlflow.set_experiment(
        EVALUATION_EXPERIMENT
    )

    with mlflow.start_run(
        run_name="Champion_Final_Evaluation"
    ):

        mlflow.log_param(
            "champion_model",
            champion_name
        )

        mlflow.log_param(
            "selection_method",
            "highest_cross_validation_accuracy"
        )

        mlflow.log_metrics({

            "test_accuracy": champion_metrics["accuracy"],

            "test_precision_macro": champion_metrics["precision_macro"],

            "test_recall_macro": champion_metrics["recall_macro"],

            "test_f1_macro": champion_metrics["f1_macro"],

            "champion_cv_accuracy": champion_cv_accuracy,

            "champion_training_accuracy": float(
                champion_row["train_accuracy"]
            ),

            "champion_training_time": float(
                champion_row["train_time"]
            ),

            "champion_prediction_time": float(
                champion_row["test_time"]
            ),

            "champion_model_size": float(
                champion_row["model_size"]
            ),
        })

        # Log evaluation artifacts
        mlflow.log_artifact(
            str(METRICS_PATH)
        )

        mlflow.log_artifact(
            str(DETAILS_PATH)
        )

        mlflow.log_artifact(
            str(COMPARISON_CSV_PATH)
        )

        print("\nMLflow evaluation logging completed.")


    # --------------------------------------------------------
    # FINAL OUTPUT
    # --------------------------------------------------------

    print("\n")
    print("=" * 65)
    print("FINAL CHAMPION EVALUATION")
    print("=" * 65)

    print("Champion Model:", champion_name)

    print(
        "Champion CV Accuracy:",
        f"{champion_cv_accuracy:.4f}"
    )

    print(
        "Champion Test Accuracy:",
        f"{champion_metrics['accuracy']:.4f}"
    )

    print(
        "Champion Test Precision:",
        f"{champion_metrics['precision_macro']:.4f}"
    )

    print(
        "Champion Test Recall:",
        f"{champion_metrics['recall_macro']:.4f}"
    )

    print(
        "Champion Test F1 Macro:",
        f"{champion_metrics['f1_macro']:.4f}"
    )

    print("\n")
    print("=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(
        comparison_df.to_string(index=False)
    )

    print("\nReports generated:")
    print("- reports/model_comparison.csv")
    print("- reports/metrics.json")
    print("- reports/evaluation_details.json")

    print("\nFINAL EVALUATION COMPLETED SUCCESSFULLY!")


# ============================================================
# 6. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()