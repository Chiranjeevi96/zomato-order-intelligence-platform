"""Model loading and prediction for the API (Part E task 1).

The saved Part B pipelines already start with build_features (wrapped in a FunctionTransformer
holding the training-set restaurant counts), so the service only turns a request into a one-row
DataFrame with the raw order columns and calls the pipeline. No feature is computed here.
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
ETA_PATH = MODELS_DIR / "eta_pipeline.joblib"
CANCEL_PATH = MODELS_DIR / "cancel_pipeline.joblib"
THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"
EXPERIMENT_LOG = PROJECT_ROOT / "experiments" / "experiment_log.csv"

# Raw request fields, in the order of the orders table.
REQUEST_FIELDS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
                  "rider_load", "weather", "payment_mode", "promo_used"]


def file_version(path: Path, estimator) -> str:
    """Model class plus the first 12 characters of the file's SHA-256, e.g. Lasso-1b2d361d1250."""
    return f"{type(estimator).__name__}-{hashlib.sha256(path.read_bytes()).hexdigest()[:12]}"


def first_transformer(pipeline: Pipeline):
    """The first leaf step of a (possibly nested) pipeline."""
    step = pipeline.steps[0][1]
    return first_transformer(step) if isinstance(step, Pipeline) else step


def starts_with_build_features(pipeline: Pipeline) -> bool:
    step = first_transformer(pipeline)
    return isinstance(step, FunctionTransformer) and step.func is build_features


def load_models() -> dict:
    """Read both pipelines, the threshold and the ETA test RMSE once (called at API startup)."""
    eta = joblib.load(ETA_PATH)
    cancel = joblib.load(CANCEL_PATH)
    for name, pipe in [("ETA", eta), ("cancellation", cancel)]:
        assert starts_with_build_features(pipe), f"{name} pipeline does not start with build_features"
    threshold_info = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    final = pd.read_csv(EXPERIMENT_LOG).set_index("run_id").loc["FINAL"]
    return {
        "eta": eta, "cancel": cancel,
        "eta_version": file_version(ETA_PATH, eta.steps[-1][1]),
        "cancel_version": file_version(CANCEL_PATH, cancel.steps[-1][1]),
        "threshold": float(threshold_info["threshold"]),
        "threshold_info": threshold_info,
        "eta_test_rmse": float(final["test_rmse"]),
    }


def to_frame(order: dict) -> pd.DataFrame:
    """One request as a one-row DataFrame with the same columns and dtypes as data/test.csv."""
    row = {field: order[field] for field in REQUEST_FIELDS}
    row["order_ts"] = pd.Timestamp(row["order_ts"]).strftime("%Y-%m-%d %H:%M:%S")
    frame = pd.DataFrame([row])
    for column in ["order_value_inr", "distance_km", "rider_load"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    frame["weather"] = frame["weather"].astype(object).where(frame["weather"].notna(), np.nan)
    return frame


def predict_eta(models: dict, order: dict) -> float:
    return float(models["eta"].predict(to_frame(order))[0])


def predict_cancel(models: dict, order: dict) -> float:
    return float(models["cancel"].predict_proba(to_frame(order))[0, 1])


def model_info(models: dict) -> dict:
    return {
        "eta_model": {"name": type(models["eta"].steps[-1][1]).__name__, "version": models["eta_version"],
                      "file": "models/eta_pipeline.joblib", "test_rmse_minutes": models["eta_test_rmse"]},
        "cancel_risk_model": {"name": type(models["cancel"].steps[-1][1]).__name__,
                              "version": models["cancel_version"], "file": "models/cancel_pipeline.joblib",
                              "threshold": models["threshold"],
                              "threshold_selected_on": models["threshold_info"].get("selected_on")},
        "request_fields": REQUEST_FIELDS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "first_pipeline_step": "build_features (FunctionTransformer with training-set restaurant counts)",
    }
