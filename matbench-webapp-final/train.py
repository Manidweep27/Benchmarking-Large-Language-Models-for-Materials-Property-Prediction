"""Train RF, XGBoost and SVR/SVC for each property and record accuracy and cost."""
import json, os, platform, threading, time
from multiprocessing import Process, Queue
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, mean_absolute_error, mean_squared_error,
                             r2_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor

from config import MODELS, PROPERTIES, model_label
from features import featurize

ROOT = Path(__file__).parent
SEED = 42


def build(key, task="regression"):
    if task == "classification":
        if key == "rf":
            return RandomForestClassifier(n_estimators=100, max_features=0.33, min_samples_leaf=2,
                                          random_state=SEED, n_jobs=-1)
        if key == "xgb":
            return XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=7, subsample=0.8,
                                 colsample_bytree=0.6, random_state=SEED, n_jobs=-1, eval_metric="logloss")
        return make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True,
                                                   cache_size=500, random_state=SEED))
    if key == "rf":
        return RandomForestRegressor(n_estimators=100, max_features=0.33, min_samples_leaf=2,
                                     random_state=SEED, n_jobs=-1)
    if key == "xgb":
        return XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=7, subsample=0.8,
                            colsample_bytree=0.6, random_state=SEED, n_jobs=-1)
    return make_pipeline(StandardScaler(), SVR(C=10, epsilon=0.05, gamma="scale", cache_size=500))


def load(prop):
    df = pd.read_csv(ROOT / "data" / f"{prop}.csv")
    X = np.vstack([featurize(f) for f in df.formula])
    return X, df.target.to_numpy(), df.formula.to_numpy()


def split(n):
    """80% train, 10% validation, 10% test."""
    train, rest = train_test_split(np.arange(n), test_size=0.2, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, random_state=SEED)
    return train, val, test


class PeakMemory(threading.Thread):
    """Samples this process's RAM so we can report the increase during training."""
    def __init__(self):
        super().__init__(daemon=True)
        self.proc = psutil.Process()
        self.start_rss = self.peak = self.proc.memory_info().rss
        self.running = True

    def run(self):
        while self.running:
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.01)

    def stop(self):
        self.running = False
        self.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)
        return (self.peak - self.start_rss) / 1e6


def run_one(prop, key, queue):
    # Separate process per model, so memory readings do not affect each other.
    task = PROPERTIES[prop]["task"]
    X, y, _ = load(prop)
    train, _, test = split(len(y))
    model = build(key, task=task)
    memory = PeakMemory()
    memory.start()
    t0 = time.perf_counter()
    model.fit(X[train], y[train])
    train_s = time.perf_counter() - t0
    ram_mb = memory.stop()

    t0 = time.perf_counter()
    if task == "classification":
        prob = model.predict_proba(X[test])[:, 1]
    else:
        pred = model.predict(X[test])
    infer_s = time.perf_counter() - t0

    path = ROOT / "models" / f"{prop}_{key}.joblib"
    joblib.dump(model, path, compress=3)

    out = {
        "train_s": train_s,
        "infer_s_per_1000": infer_s / len(test) * 1000,
        "ram_mb": ram_mb,
        "size_mb": os.path.getsize(path) / 1e6,
        "invalid_pct": 0.0,
    }
    if task == "classification":
        out["roc_auc"] = float(roc_auc_score(y[test], prob))
        out["accuracy"] = float(accuracy_score(y[test], (prob >= 0.5).astype(int)))
    else:
        mae = mean_absolute_error(y[test], pred)
        mad = np.mean(np.abs(y[test] - y[test].mean()))
        out.update({
            "mae": float(mae),
            "rmse": float(np.sqrt(mean_squared_error(y[test], pred))),
            "r2": float(r2_score(y[test], pred)),
            "mad_mae": float(mad / mae),
        })
    queue.put(out)


if __name__ == "__main__":
    (ROOT / "models").mkdir(exist_ok=True)
    results = {"machine": f"{platform.system()}, {os.cpu_count()} CPU cores", "properties": {}}
    for prop, info in PROPERTIES.items():
        n = len(pd.read_csv(ROOT / "data" / f"{prop}.csv"))
        train, val, test = split(n)
        entry = {"n": n, "n_train": len(train), "n_test": len(test), "models": {}}
        for key in MODELS:
            label = model_label(prop, key)
            queue = Queue()
            p = Process(target=run_one, args=(prop, key, queue))
            p.start()
            p.join()
            if p.exitcode != 0:
                raise SystemExit(f"Training failed: {prop} {label}")
            r = entry["models"][key] = queue.get()
            if info["task"] == "classification":
                print(f"{prop:18s}{label:15s} AUC={r['roc_auc']:.3f} Acc={r['accuracy']:.3f} "
                      f"time={r['train_s']:.1f}s size={r['size_mb']:.1f}MB")
            else:
                print(f"{prop:18s}{label:15s} MAE={r['mae']:.3f} R2={r['r2']:.3f} "
                      f"MAD:MAE={r['mad_mae']:.2f} time={r['train_s']:.1f}s size={r['size_mb']:.1f}MB")
        results["properties"][prop] = entry
    (ROOT / "models" / "results.json").write_text(json.dumps(results, indent=2))
    print("Done. Now run: python backend/setup_db.py")
