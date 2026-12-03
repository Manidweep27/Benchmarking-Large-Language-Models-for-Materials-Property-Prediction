"""Runs the trained ML models and LLMs for one chemical formula."""
import importlib.util
import logging
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # the model code lives in the project root

from config import MODELS, PROPERTIES  # noqa: E402
from features import featurize, parse_formula  # noqa: E402

log = logging.getLogger("predictor")
HAS_LLM = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))

missing = [f"{p}_{m}" for p in PROPERTIES for m in MODELS
           if not (ROOT / "models" / f"{p}_{m}.joblib").exists()]
if missing:
    raise SystemExit("Trained models not found. Run 'python train.py' in the project folder.")

ML = {(p, m): joblib.load(ROOT / "models" / f"{p}_{m}.joblib")
      for p in PROPERTIES for m in MODELS}


def composition_key(formula):
    """'Ga2As2' and 'GaAs' give the same key."""
    comp = parse_formula(formula)
    total = sum(comp.values())
    return ";".join(f"{el}:{n / total:.4f}" for el, n in sorted(comp.items()))


def real_units(prop, value):
    return 10 ** value if PROPERTIES[prop]["log10"] else value


def clean(prop, value):
    value = real_units(prop, float(value))
    return max(value, 0.0) if prop == "band_gap" else value


def predict_ml(prop, formula):
    x = featurize(formula).reshape(1, -1)
    return [{"key": key, "model": name, "value": clean(prop, ML[prop, key].predict(x)[0]), "note": ""}
            for key, name in MODELS.items()]


def _qwen(prop, formula):
    import llm_predict
    value = llm_predict.qwen(prop, formula)
    return value, "" if value is not None else "no valid number in reply"


def _t5(prop, formula):
    import llm_predict
    value = llm_predict.t5(prop, formula)
    return (None, "not trained for this property") if value is None else (clean(prop, value), "")


def _llmprop(prop, formula):
    import llmprop_run
    return clean(prop, llmprop_run.predict(prop, formula)), ""


def predict_llm(prop, formula):
    models = [("fewshot", "Qwen2.5-0.5B (5-shot)", _qwen),
              ("finetune", "T5-small (fine-tuned)", _t5)]
    if (ROOT / "llm_models" / f"{prop}_llmprop" / "head.pt").exists():
        models.append(("llmprop", "LLM-Prop (our version)", _llmprop))
    rows = []
    for key, name, run in models:
        try:
            value, note = run(prop, formula)
        except Exception as e:  # one broken model must not break the whole page
            log.exception("%s failed", name)
            value, note = None, f"could not run: {type(e).__name__}"
        rows.append({"key": key, "model": name, "value": value, "note": note})
    return rows
