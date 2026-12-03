import importlib.util
import json
from pathlib import Path

import joblib
from flask import Flask, render_template, request

from config import MODELS, PAPER, PROPERTIES
from features import featurize, parse_formula
from train import load, split

ROOT = Path(__file__).parent
if not (ROOT / "models" / "results.json").exists():
    raise SystemExit("Models not found. Run 'python train.py' first.")

app = Flask(__name__)
RESULTS = json.loads((ROOT / "models" / "results.json").read_text())
LOADED = {(p, m): joblib.load(ROOT / "models" / f"{p}_{m}.joblib")
          for p in PROPERTIES for m in MODELS}


def composition_key(formula):
    comp = parse_formula(formula)
    total = sum(comp.values())
    return tuple(sorted((el, round(n / total, 4)) for el, n in comp.items()))


def build_lookup(prop):
    """composition -> (dataset value, which split it was in)"""
    _, y, formulas = load(prop)
    train, val, test = split(len(y))
    table = {}
    for name, idx in (("training", train), ("validation", val), ("test", test)):
        for i in idx:
            table[composition_key(formulas[i])] = (float(y[i]), name)
    return table


LOOKUP = {p: build_lookup(p) for p in PROPERTIES}


def real_units(prop, value):
    return 10 ** value if PROPERTIES[prop]["log10"] else value


# LLMs are optional: the app still works if torch is not installed.
HAS_LLM = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))


def llm_rows(prop, formula):
    rows = []
    for label, kind in (("Qwen2.5-0.5B (5-shot)", "fewshot"), ("T5-small (fine-tuned)", "finetune")):
        path = ROOT / "llm_results" / f"{prop}_{kind}.json"
        stats = json.loads(path.read_text()) if path.exists() else None
        if stats and stats.get("trial"):
            stats = None  # never show scores from a trial run
        value, note = None, ""
        try:
            import llm_predict
            if kind == "fewshot":
                value = llm_predict.qwen(prop, formula)
                note = "" if value is not None else "no valid number in reply"
            else:
                value = llm_predict.t5(prop, formula)
                if value is None:
                    note = "trained model not found (see README)"
                else:
                    value = real_units(prop, value)
                    if prop == "band_gap":
                        value = max(value, 0.0)
        except Exception as e:  # show the problem in the table, keep the page working
            app.logger.exception("LLM prediction failed")
            note = f"could not run: {type(e).__name__}"
        rows.append((label, value, stats, note))

    # LLM-Prop appears only once its trained model is in the folder.
    if (ROOT / "llm_models" / f"{prop}_llmprop" / "head.pt").exists():
        path = ROOT / "llm_results" / f"{prop}_llmprop.json"
        stats = json.loads(path.read_text()) if path.exists() else None
        value, note = None, ""
        try:
            import llmprop_run
            value = real_units(prop, llmprop_run.predict(prop, formula))
            if prop == "band_gap":
                value = max(value, 0.0)
        except Exception as e:
            app.logger.exception("LLM-Prop prediction failed")
            note = f"could not run: {type(e).__name__}"
        rows.append(("LLM-Prop (our version)", value, stats, note))
    return rows


def clean_val(prop, value):
    if PROPERTIES[prop]["task"] == "classification":
        return min(max(float(value), 0.0), 1.0)
    value = real_units(prop, float(value))
    return max(value, 0.0) if prop == "band_gap" else value


@app.route("/", methods=["GET", "POST"])
def predict():
    formula = request.form.get("formula", "").strip()
    prop = request.form.get("property", "band_gap")
    if prop not in PROPERTIES:
        prop = "band_gap"
    result = error = None
    use_llm = HAS_LLM and (request.method == "GET" or "llm" in request.form)
    if request.method == "POST":
        try:
            x = featurize(formula).reshape(1, -1)
            rows = []
            is_cls = PROPERTIES[prop]["task"] == "classification"
            for key, label in MODELS.items():
                raw = LOADED[prop, key].predict_proba(x)[0][1] if is_cls else LOADED[prop, key].predict(x)[0]
                rows.append((label, clean_val(prop, raw), RESULTS["properties"][prop]["models"][key], ""))
            if use_llm:
                rows += llm_rows(prop, formula)
            known = LOOKUP[prop].get(composition_key(formula))
            if known:
                known = (real_units(prop, known[0]), known[1])
            result = {"rows": rows, "known": known}
        except ValueError as e:
            error = str(e)
    return render_template("predict.html", has_llm=HAS_LLM, use_llm=use_llm, properties=PROPERTIES, prop=prop,
                           formula=formula, result=result, error=error)


@app.route("/compare")
def compare():
    prop = request.args.get("property", "band_gap")
    if prop not in PROPERTIES:
        prop = "band_gap"
    entry = RESULTS["properties"][prop]
    charts = []
    metric = "roc_auc" if PROPERTIES[prop]["task"] == "classification" else "mad_mae"
    metric_title = "Accuracy: ROC AUC (higher is better)" if metric == "roc_auc" else "Accuracy: MAD:MAE (higher is better)"
    for title, field in ((metric_title, metric),
                         ("Training time in seconds (lower is better)", "train_s"),
                         ("Prediction time, seconds per 1,000 samples (lower is better)", "infer_s_per_1000"),
                         ("Model size in MB (lower is better)", "size_mb")):
        top = max((m.get(field) or 0) for m in entry["models"].values()) or 1
        charts.append((title, [(MODELS[k], m.get(field) or 0, 100 * (m.get(field) or 0) / top)
                               for k, m in entry["models"].items()]))
    llm = [json.loads(f.read_text()) for f in sorted((ROOT / "llm_results").glob(f"{prop}_*.json"))]
    return render_template("compare.html", llm=llm, properties=PROPERTIES, prop=prop, entry=entry,
                           models=MODELS, charts=charts, paper=PAPER.get(prop),
                           machine=RESULTS["machine"])


@app.route("/about")
def about():
    return render_template("about.html", properties=PROPERTIES, results=RESULTS["properties"])


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
