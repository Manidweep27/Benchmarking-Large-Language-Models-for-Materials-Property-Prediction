"""Standalone CatBoost predictor for all configured materials properties."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import joblib
import numpy as np

from config import PROPERTIES
from features import featurize

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
HAS_CATBOOST = importlib.util.find_spec("catboost") is not None


class CatBoostPredictor:
    """Loads per-property CatBoost models and runs regression or classification inference."""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else MODEL_DIR
        self.models: dict[str, object] = {}

    def load_model(self, property_name: str):
        if property_name not in PROPERTIES:
            raise ValueError(f"Unknown property: {property_name}")

        if not HAS_CATBOOST:
            raise ImportError(
                "catboost is not installed in the active Python environment. "
                "Install it with: pip install catboost"
            )

        if property_name not in self.models:
            joblib_path = self.model_dir / f"{property_name}_catboost.joblib"
            cbm_path = self.model_dir / f"{property_name}_catboost.cbm"

            if joblib_path.exists():
                self.models[property_name] = joblib.load(joblib_path)
            elif cbm_path.exists():
                from catboost import CatBoostClassifier, CatBoostRegressor

                cls = (
                    CatBoostClassifier
                    if PROPERTIES[property_name]["task"] == "classification"
                    else CatBoostRegressor
                )
                model = cls()
                model.load_model(str(cbm_path))
                self.models[property_name] = model
            else:
                raise FileNotFoundError(
                    f"CatBoost model not found for '{property_name}'. "
                    f"Expected {joblib_path} (run 'python train.py')."
                )

        return self.models[property_name]

    def predict(self, formula: str, property_name: str) -> dict:
        if not formula or not formula.strip():
            raise ValueError("Please enter a chemical formula.")

        model = self.load_model(property_name)
        features = np.asarray(featurize(formula.strip()), dtype=float).reshape(1, -1)
        info = PROPERTIES[property_name]
        task = info["task"]

        if task == "classification":
            probabilities = model.predict_proba(features)[0]
            classes = list(model.classes_)
            if 1 not in classes:
                raise ValueError("The trained classifier does not contain class 1.")

            metal_probability = float(probabilities[classes.index(1)])
            metal_probability = min(max(metal_probability, 0.0), 1.0)
            prediction = int(metal_probability >= 0.5)
            return {
                "model": "CatBoost",
                "property": property_name,
                "prediction": prediction,
                "label": "Metal" if prediction == 1 else "Non-metal",
                "metal_probability": metal_probability,
                "non_metal_probability": 1.0 - metal_probability,
            }

        prediction = float(model.predict(features)[0])
        if info["log10"]:
            prediction = 10.0 ** prediction
        if property_name in ("band_gap", "energy_above_hull"):
            prediction = max(prediction, 0.0)

        return {
            "model": "CatBoost",
            "property": property_name,
            "prediction": prediction,
            "unit": info["unit"],
        }


if __name__ == "__main__":
    predictor = CatBoostPredictor()
    test_formula = "SiO2"
    for prop_name in PROPERTIES:
        try:
            result = predictor.predict(test_formula, prop_name)
            print(f"\n{prop_name}:")
            print(result)
        except Exception as error:
            print(f"\n{prop_name}: {error}")
