from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from fastapi import Body, FastAPI, HTTPException, Request


logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path("artifacts/bank_marketing_model.joblib")
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
REQUIRED_BUNDLE_KEYS = {
    "model",
    "features",
    "threshold",
    "positive_label",
    "negative_label",
}


def load_model_bundle(path: Path) -> dict[str, Any]:
    """Load and validate the exported model bundle.

    Only load joblib files that you created and trust: pickle-based formats can
    execute code during loading.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found at '{path}'. "
            "Place bank_marketing_model.joblib in the artifacts/ directory "
            "or set MODEL_PATH to its location."
        )

    bundle = joblib.load(path)

    if not isinstance(bundle, dict):
        raise ValueError("The model artifact must contain a dictionary bundle.")

    missing_keys = REQUIRED_BUNDLE_KEYS - bundle.keys()
    if missing_keys:
        raise ValueError(
            "The model bundle is missing required keys: "
            + ", ".join(sorted(missing_keys))
        )

    model = bundle["model"]
    features = bundle["features"]
    threshold = bundle["threshold"]

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The exported model must implement predict_proba() for threshold-based predictions."
        )

    if not hasattr(model, "classes_"):
        raise ValueError("The exported model must be fitted before it is saved.")

    if not isinstance(features, (list, tuple)) or not features:
        raise ValueError("The model bundle must contain a non-empty feature list.")

    if len(features) != len(set(features)):
        raise ValueError("The model bundle contains duplicate feature names.")

    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("The classification threshold must be between 0 and 1.")

    classes = list(model.classes_)
    if bundle["positive_label"] not in classes:
        raise ValueError("positive_label is not present in the model's fitted classes_.")
    if bundle["negative_label"] not in classes:
        raise ValueError("negative_label is not present in the model's fitted classes_.")

    saved_version = bundle.get("sklearn_version")
    if saved_version and saved_version != sklearn.__version__:
        logger.warning(
            "The model was exported with scikit-learn %s, but the API is running %s. "
            "Load compatibility is not guaranteed; use the same scikit-learn version.",
            saved_version,
            sklearn.__version__,
        )

    bundle["features"] = list(features)
    bundle["threshold"] = float(threshold)
    return bundle


def to_python_scalar(value: Any) -> Any:
    """Convert NumPy scalar labels to JSON-serializable Python values."""
    if isinstance(value, np.generic):
        return value.item()
    return value


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading model artifact from %s", MODEL_PATH)
    app.state.model_bundle = load_model_bundle(MODEL_PATH)
    logger.info(
        "Model loaded: %s (%d features, threshold %.2f)",
        app.state.model_bundle.get("model_name", "Bank Marketing model"),
        len(app.state.model_bundle["features"]),
        app.state.model_bundle["threshold"],
    )
    yield
    app.state.model_bundle = None


app = FastAPI(
    title="Bank Marketing Prediction API",
    description=(
        "Predicts whether a bank client is likely to subscribe to a term deposit. "
        "The exported Random Forest pipeline includes preprocessing and uses the "
        "saved classification threshold."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def get_bundle(request: Request) -> dict[str, Any]:
    bundle = getattr(request.app.state, "model_bundle", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return bundle


@app.get("/", tags=["General"])
async def root() -> dict[str, str]:
    return {
        "message": "Bank Marketing Prediction API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["General"])
async def health(request: Request) -> dict[str, str]:
    if getattr(request.app.state, "model_bundle", None) is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return {"status": "ok", "model_status": "loaded"}


@app.get("/model-info", tags=["Model"])
async def model_info(request: Request) -> dict[str, Any]:
    bundle = get_bundle(request)
    return {
        "model_name": bundle.get("model_name", "Bank Marketing model"),
        "n_features": len(bundle["features"]),
        "features": bundle["features"],
        "threshold": bundle["threshold"],
        "positive_label": to_python_scalar(bundle["positive_label"]),
        "negative_label": to_python_scalar(bundle["negative_label"]),
        "exported_with_sklearn": bundle.get("sklearn_version"),
        "running_with_sklearn": sklearn.__version__,
    }


@app.post("/predict", tags=["Predictions"])
async def predict(
    request: Request,
    payload: dict[str, Any] = Body(
        ...,
        description="One customer record. Include every feature returned by GET /model-info.",
    ),
) -> dict[str, Any]:
    """Return a prediction for one customer.

    The JSON object must contain every feature listed by GET /model-info.
    Values may be null when the fitted preprocessing pipeline supports
    imputing missing values. Unknown fields are rejected to catch typos.
    """
    bundle = get_bundle(request)
    features = bundle["features"]

    missing_fields = [feature for feature in features if feature not in payload]
    extra_fields = [feature for feature in payload if feature not in features]

    if missing_fields or extra_fields:
        details: dict[str, Any] = {}
        if missing_fields:
            details["missing_fields"] = missing_fields
        if extra_fields:
            details["unknown_fields"] = extra_fields
        details["expected_fields"] = features
        raise HTTPException(status_code=422, detail=details)

    # Nested objects/arrays are not valid tabular feature values.
    non_scalar_fields = [
        feature
        for feature in features
        if isinstance(payload[feature], (dict, list))
    ]
    if non_scalar_fields:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Feature values must be scalar JSON values or null.",
                "invalid_fields": non_scalar_fields,
            },
        )

    # Preserve the exact feature order used when the model was trained.
    input_frame = pd.DataFrame(
        [{feature: payload[feature] for feature in features}],
        columns=features,
    )

    model = bundle["model"]
    positive_label = bundle["positive_label"]
    negative_label = bundle["negative_label"]
    threshold = bundle["threshold"]

    try:
        probabilities = model.predict_proba(input_frame)[0]
        classes = list(model.classes_)
        positive_index = classes.index(positive_label)
        positive_probability = float(probabilities[positive_index])

        # Apply the threshold selected during model validation, not predict()'s
        # default 0.50 cutoff.
        prediction = (
            positive_label
            if positive_probability >= threshold
            else negative_label
        )

        probability_by_class = {
            str(to_python_scalar(label)): float(probability)
            for label, probability in zip(classes, probabilities)
        }

    except (TypeError, ValueError) as exc:
        logger.exception("Invalid feature data supplied to the model.")
        raise HTTPException(
            status_code=422,
            detail=f"The supplied feature values could not be processed: {exc}",
        ) from exc
    except Exception as exc:
        logger.exception("Prediction failed.")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the API logs for details.",
        ) from exc

    return {
        "prediction": to_python_scalar(prediction),
        "positive_label": to_python_scalar(positive_label),
        "probability_positive": positive_probability,
        "probabilities": probability_by_class,
        "threshold": threshold,
        "model_name": bundle.get("model_name", "Bank Marketing model"),
    }
