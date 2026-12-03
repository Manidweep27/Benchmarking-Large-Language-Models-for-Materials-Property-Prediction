"""Runs the trained ML models and LLMs for one chemical formula (and optional CIF/description)."""
import importlib.util
import logging
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # the model code lives in the project root

from config import MODELS, PROPERTIES, model_label  # noqa: E402
from features import canonical_formula, featurize, parse_formula  # noqa: E402
from llm_run import build_prompt_text  # noqa: E402

log = logging.getLogger("predictor")
HAS_LLM = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))

missing = [f"{p}_{m}" for p in PROPERTIES for m in MODELS
           if not (ROOT / "models" / f"{p}_{m}.joblib").exists()]
ML = {}
if not missing:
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
    info = PROPERTIES[prop]
    if info["task"] == "classification":
        return min(max(float(value), 0.0), 1.0)
    value = real_units(prop, float(value))
    return max(value, 0.0) if prop == "band_gap" else value


def class_note(prop, value):
    if value is None or PROPERTIES[prop]["task"] != "classification":
        return ""
    return "Metal (band gap = 0)" if value >= 0.5 else "Non-metal (band gap > 0)"


def predict_ml(prop, formula):
    if not ML:
        raise RuntimeError("Trained models not found. Run 'python train.py' in the project folder.")
    x = featurize(formula).reshape(1, -1)
    is_cls = PROPERTIES[prop]["task"] == "classification"
    rows = []
    for key in MODELS:
        model = ML[prop, key]
        raw = model.predict_proba(x)[0][1] if is_cls else model.predict(x)[0]
        val = clean(prop, raw)
        rows.append({
            "key": key,
            "model": model_label(prop, key),
            "value": val,
            "note": class_note(prop, val),
            "raw_reply": "",
        })
    return rows


def _qwen(prop, target_input, modality="composition", shots=5):
    import llm_predict
    value, raw_reply = llm_predict.qwen(prop, target_input, modality=modality, shots=shots, return_raw=True)
    if value is not None:
        value = clean(prop, value)
        note = class_note(prop, value)
    else:
        note = "no valid number in reply"
    return value, note, raw_reply


def _t5(prop, formula):
    import llm_predict
    value = llm_predict.t5(prop, canonical_formula(formula))
    if value is None:
        return None, "not trained for this property", ""
    val = clean(prop, value)
    return val, class_note(prop, val), ""


def _llmprop(prop, formula):
    import llmprop_run
    val = clean(prop, llmprop_run.predict(prop, canonical_formula(formula)))
    return val, class_note(prop, val), ""


def build_llm_prompt(prop, formula, modality="composition", cif_text="", description="", shots=5):
    """Build the exact LLM4Mat-Bench prompt string for the selected modality."""
    target_input = formula
    if modality == "cif" and cif_text:
        target_input = cif_text
    elif modality == "description" and description:
        target_input = description
    else:
        modality = "composition"
    return build_prompt_text(prop, target_input, modality=modality, shots=shots), target_input, modality


def predict_llm(prop, formula, modality="composition", cif_text="", description="", shots=5):
    _, target_input, used_modality = build_llm_prompt(
        prop, formula, modality=modality, cif_text=cif_text, description=description, shots=shots
    )
    qwen_label = f"Qwen2.5-0.5B ({shots}-shot, {used_modality})"
    qwen_key = "0shot" if shots == 0 else "fewshot"
    models = [
        (qwen_key, qwen_label, lambda p, f: _qwen(p, target_input, modality=used_modality, shots=shots)),
        ("finetune", "T5-small (fine-tuned)", _t5),
    ]
    if (ROOT / "llm_models" / f"{prop}_llmprop" / "head.pt").exists():
        models.append(("llmprop", "LLM-Prop (our version)", _llmprop))

    rows = []
    for key, name, run in models:
        try:
            value, note, raw_reply = run(prop, formula)
        except Exception as e:  # one broken model must not break the whole page
            log.exception("%s failed", name)
            value, note, raw_reply = None, f"could not run: {type(e).__name__}", ""
        rows.append({"key": key, "model": name, "value": value, "note": note, "raw_reply": raw_reply})
    return rows
