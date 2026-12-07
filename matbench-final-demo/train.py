
"""Train RF, XGBoost, SVR/SVC and CatBoost for each property."""

import json
import os
import platform
import threading
import time

from multiprocessing import Process, Queue
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except ImportError:  # Allow inference/split helpers to load when catboost is unavailable
    CatBoostClassifier = None
    CatBoostRegressor = None

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score
)

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from xgboost import XGBClassifier, XGBRegressor

from config import MODELS, PROPERTIES, model_label
from features import featurize


ROOT = Path(__file__).resolve().parent
SEED = 42


def build(key, task="regression"):

    # Classification models
    if task == "classification":

        if key == "rf":
            return RandomForestClassifier(
                n_estimators=100,
                max_features=0.33,
                min_samples_leaf=2,
                random_state=SEED,
                n_jobs=-1
            )

        if key == "xgb":
            return XGBClassifier(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=7,
                subsample=0.8,
                colsample_bytree=0.6,
                random_state=SEED,
                n_jobs=-1,
                eval_metric="logloss"
            )

        if key == "catboost":
            if CatBoostClassifier is None:
                raise ImportError("catboost is required to train CatBoostClassifier")
            return CatBoostClassifier(
                iterations=500,
                depth=6,
                learning_rate=0.05,
                verbose=False,
                random_seed=SEED,
                allow_writing_files=False
            )

        return make_pipeline(
            StandardScaler(),
            SVC(
                C=10,
                gamma="scale",
                probability=True,
                cache_size=500,
                random_state=SEED
            )
        )

    # Regression models
    if key == "rf":
        return RandomForestRegressor(
            n_estimators=100,
            max_features=0.33,
            min_samples_leaf=2,
            random_state=SEED,
            n_jobs=-1
        )

    if key == "xgb":
        return XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.6,
            random_state=SEED,
            n_jobs=-1
        )

    if key == "catboost":
        if CatBoostRegressor is None:
            raise ImportError("catboost is required to train CatBoostRegressor")
        return CatBoostRegressor(
            iterations=500,
            depth=6,
            learning_rate=0.05,
            loss_function="RMSE",
            verbose=False,
            random_seed=SEED,
            allow_writing_files=False
        )

    return make_pipeline(
        StandardScaler(),
        SVR(
            C=10,
            epsilon=0.05,
            gamma="scale",
            cache_size=500
        )
    )


def load(prop):

    df = pd.read_csv(ROOT / "data" / f"{prop}.csv")

    X = np.vstack([
        featurize(formula)
        for formula in df.formula
    ])

    return X, df.target.to_numpy(), df.formula.to_numpy()


def split(n):
    """80% train, 10% validation, 10% test."""

    train, rest = train_test_split(
        np.arange(n),
        test_size=0.2,
        random_state=SEED
    )

    val, test = train_test_split(
        rest,
        test_size=0.5,
        random_state=SEED
    )

    return train, val, test


class PeakMemory(threading.Thread):
    """Measures peak RAM usage during training."""

    def __init__(self):

        super().__init__(daemon=True)

        self.proc = psutil.Process()

        self.start_rss = self.peak = (
            self.proc.memory_info().rss
        )

        self.running = True

    def run(self):

        while self.running:

            self.peak = max(
                self.peak,
                self.proc.memory_info().rss
            )

            time.sleep(0.01)

    def stop(self):

        self.running = False
        self.join()

        self.peak = max(
            self.peak,
            self.proc.memory_info().rss
        )

        return (self.peak - self.start_rss) / 1e6


def run_one(prop, key, queue):

    # Identify task
    task = PROPERTIES[prop]["task"]

    # Load actual dataset
    X, y, _ = load(prop)

    # Use existing train/test split
    train, _, test = split(len(y))

    # Build model
    model = build(key, task=task)

    # Measure memory and training time
    memory = PeakMemory()
    memory.start()

    t0 = time.perf_counter()

    model.fit(X[train], y[train])

    train_s = time.perf_counter() - t0

    ram_mb = memory.stop()

    # Measure prediction time
    t0 = time.perf_counter()

    if task == "classification":

        prob = model.predict_proba(X[test])[:, 1]

    else:

        pred = model.predict(X[test])

    infer_s = time.perf_counter() - t0

    # Save model
    path = ROOT / "models" / f"{prop}_{key}.joblib"

    joblib.dump(model, path, compress=3)

    # Common evaluation metrics
    out = {
        "train_s": float(train_s),
        "infer_s_per_1000": float(
            infer_s / len(test) * 1000
        ),
        "ram_mb": float(ram_mb),
        "size_mb": float(
            os.path.getsize(path) / 1e6
        ),
        "invalid_pct": 0.0
    }

    # Classification evaluation
    if task == "classification":

        out["roc_auc"] = float(
            roc_auc_score(y[test], prob)
        )

        out["accuracy"] = float(
            accuracy_score(
                y[test],
                (prob >= 0.5).astype(int)
            )
        )

    # Regression evaluation
    else:

        mae = mean_absolute_error(
            y[test],
            pred
        )

        mad = np.mean(
            np.abs(y[test] - y[test].mean())
        )

        out.update({

            "mae": float(mae),

            "rmse": float(
                np.sqrt(
                    mean_squared_error(y[test], pred)
                )
            ),

            "r2": float(
                r2_score(y[test], pred)
            ),

            "mad_mae": float(
                mad / mae if mae != 0 else 0.0
            )
        })

    queue.put(out)


if __name__ == "__main__":

    # Create model directory
    (ROOT / "models").mkdir(exist_ok=True)

    # Automatically include CatBoost
    model_keys = list(MODELS)

    if "catboost" not in model_keys:
        model_keys.append("catboost")

    # Initialize benchmark results
    results = {
        "machine": (
            f"{platform.system()}, {os.cpu_count()} CPU cores"
        ),
        "properties": {}
    }

    # Train models for every property
    for prop, info in PROPERTIES.items():

        n = len(
            pd.read_csv(ROOT / "data" / f"{prop}.csv")
        )

        train, val, test = split(n)

        entry = {
            "n": n,
            "n_train": len(train),
            "n_test": len(test),
            "models": {}
        }

        for key in model_keys:

            label = model_label(prop, key)

            queue = Queue()

            p = Process(
                target=run_one,
                args=(prop, key, queue)
            )

            p.start()
            p.join()

            if p.exitcode != 0:
                raise SystemExit(
                    f"Training failed: {prop} {label}"
                )

            r = queue.get()

            entry["models"][key] = r

            if info["task"] == "classification":

                print(
                    f"{prop:18s}{label:15s} "
                    f"AUC={r['roc_auc']:.3f} "
                    f"Acc={r['accuracy']:.3f} "
                    f"time={r['train_s']:.1f}s "
                    f"size={r['size_mb']:.1f}MB"
                )

            else:

                print(
                    f"{prop:18s}{label:15s} "
                    f"MAE={r['mae']:.3f} "
                    f"R2={r['r2']:.3f} "
                    f"MAD:MAE={r['mad_mae']:.2f} "
                    f"time={r['train_s']:.1f}s "
                    f"size={r['size_mb']:.1f}MB"
                )

        results["properties"][prop] = entry

    # Save benchmark results
    results_path = ROOT / "models" / "results.json"

    results_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print("\nCatBoost and other models trained successfully!")

    print(f"Results saved to: {results_path}")

    print("Now run: python backend/setup_db.py")
