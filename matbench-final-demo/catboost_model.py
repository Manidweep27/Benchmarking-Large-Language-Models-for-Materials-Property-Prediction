"""Standalone CatBoost training and model persistence helper."""
from __future__ import annotations

import os
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None


MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "catboost_model.cbm")


def _require_catboost():
    if CatBoostRegressor is None:
        raise ImportError(
            "catboost is not installed in the active Python environment. "
            "Install it with: pip install catboost"
        )
    return CatBoostRegressor


def train_catboost(X_train, X_test, y_train, y_test):
    cb_cls = _require_catboost()
    os.makedirs(MODEL_DIR, exist_ok=True)

    model = cb_cls(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        verbose=False,
        random_seed=42,
        allow_writing_files=False,
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    model.save_model(MODEL_PATH)

    results = {
        "model": "CatBoost",
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
    }

    return model, predictions, results


def load_catboost_model():
    cb_cls = _require_catboost()
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("CatBoost model not found. Train the model first.")

    model = cb_cls()
    model.load_model(MODEL_PATH)
    return model


def predict_with_catboost(input_data):
    model = load_catboost_model()
    return model.predict(input_data)
