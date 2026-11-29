
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

MODEL_PATH = Path("models/model.pkl")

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

VALID_CLASSES = {0, 1}


@pytest.fixture(scope="module")
def model():
    """Load the saved champion model."""

    assert MODEL_PATH.exists(), (
        f"Champion model not found at {MODEL_PATH}"
    )

    return joblib.load(MODEL_PATH)


def test_model_pipeline_structure(model):
    """Ensure the champion model has a valid pipeline structure."""

    assert hasattr(model, "predict"), (
        "Model must support predict()"
    )

    assert hasattr(model, "steps"), (
        "Model should be a scikit-learn Pipeline"
    )

    step_names = [
        name for name, _ in model.steps
    ]

    assert len(step_names) > 0, (
        "Pipeline should contain at least one step"
    )

    # Check preprocessing and model stages if present
    assert any(
        name.lower() in ["model", "classifier", "estimator"]
        for name in step_names
    ), "Pipeline missing its model/classifier stage"


def test_single_row_inference(model):
    """Test prediction on one typical credit card customer."""

    sample = pd.DataFrame(
        [[
            200000, 2, 2, 1, 35,
            0, 0, 0, 0, 0, 0,
            50000, 48000, 45000,
            42000, 40000, 38000,
            2000, 1800, 1500,
            1200, 1000, 900
        ]],
        columns=FEATURES
    )

    pred = model.predict(sample)

    assert len(pred) == 1

    assert pred[0] in VALID_CLASSES, (
        f"Invalid prediction class: {pred[0]}"
    )


def test_batch_inference_and_probabilities(model):
    """Test batch predictions and probability distributions."""

    batch = pd.DataFrame(
        [
            [
                200000, 2, 2, 1, 35,
                0, 0, 0, 0, 0, 0,
                50000, 48000, 45000,
                42000, 40000, 38000,
                2000, 1800, 1500,
                1200, 1000, 900
            ],
            [
                50000, 1, 3, 2, 45,
                2, 2, 1, 1, 1, 1,
                30000, 35000, 40000,
                45000, 50000, 55000,
                0, 0, 500,
                0, 0, 0
            ],
            [
                350000, 2, 1, 1, 29,
                -1, -1, -1, 0, 0, 0,
                10000, 12000, 15000,
                18000, 20000, 22000,
                5000, 4000, 3500,
                3000, 2500, 2000
            ],
        ],
        columns=FEATURES
    )

    preds = model.predict(batch)

    assert len(preds) == 3

    for prediction in preds:
        assert prediction in VALID_CLASSES

    if hasattr(model, "predict_proba"):

        probas = model.predict_proba(batch)

        assert probas.shape == (3, 2)

        for row in probas:
            assert np.isclose(
                np.sum(row),
                1.0,
                atol=1e-5
            )

            assert np.all(row >= 0)
            assert np.all(row <= 1)


def test_prediction_determinism(model):
    """Ensure identical inputs produce identical predictions."""

    sample = pd.DataFrame(
        [[
            150000, 2, 2, 2, 40,
            0, 0, 0, 0, 0, 0,
            40000, 38000, 35000,
            32000, 30000, 28000,
            1500, 1300, 1100,
            1000, 900, 800
        ]],
        columns=FEATURES
    )

    pred_1 = model.predict(sample)[0]
    pred_2 = model.predict(sample)[0]

    assert pred_1 == pred_2


def test_model_feature_count(model):
    """Verify the model accepts all expected input features."""

    sample = pd.DataFrame(
        np.zeros((1, len(FEATURES))),
        columns=FEATURES
    )

    prediction = model.predict(sample)

    assert len(prediction) == 1


def test_model_prediction_output(model):
    """Verify prediction output contains only valid default classes."""

    sample = pd.DataFrame(
        np.random.RandomState(42).uniform(
            0, 100, size=(10, len(FEATURES))
        ),
        columns=FEATURES
    )

    predictions = model.predict(sample)

    assert len(predictions) == 10

    assert set(predictions).issubset(VALID_CLASSES)
