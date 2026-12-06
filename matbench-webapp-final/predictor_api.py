"""Unified Materials Property Predictor integrating CrabNet, Classical ML, and LLM4Mat.

Adapts MaterialsPropertyPredictor from Welcome_To_Colab.ipynb to use real trained
models (Random Forest, XGBoost, SVR/SVC, CrabNet Attention, Compact Text-Prop, and
optional HuggingFace LLMs) across composition, CIF, and crystal-text inputs,
supporting both regression and binary classification (is_metal).
"""
from __future__ import annotations

import importlib.util
import json
import logging
from pathlib import Path

import joblib
import numpy as np

from config import BENCHMARK_MODELS, MODEL_META, MODELS, PROPERTIES, model_label
from crabnet_model import predict_crabnet
from features import ELEMENTS, canonical_formula, featurize, parse_formula
from input_parsers import normalize_formula, parse_cif
from llm_run import build_prompt_text
from text_prop_model import format_material_prompt, predict_textprop
from train import load as load_split_data, split

ROOT = Path(__file__).parent
log = logging.getLogger("predictor_api")
HAS_HF = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))


def composition_key(formula: str) -> tuple[tuple[str, float], ...]:
    comp = parse_formula(formula)
    total = sum(comp.values()) or 1.0
    return tuple(sorted((el, round(n / total, 4)) for el, n in comp.items()))


def real_units(prop: str, value: float) -> float:
    return 10 ** value if PROPERTIES[prop]["log10"] else value


def sanitize_prediction(prop: str, value: float) -> float:
    if PROPERTIES[prop]["task"] == "classification":
        return min(max(float(value), 0.0), 1.0)
    val = real_units(prop, float(value))
    return max(val, 0.0) if prop in ("band_gap", "energy_above_hull") else val


def class_note(prop: str, value: float | None) -> str:
    if value is None or PROPERTIES[prop]["task"] != "classification":
        return ""
    return "Metal (band gap = 0)" if value >= 0.5 else "Non-metal (band gap > 0)"


class MaterialsPropertyPredictor:
    """Unified multi-modal materials property predictor (CrabNet + Classical ML + LLM4Mat)."""

    def __init__(self) -> None:
        if not (ROOT / "models" / "results.json").exists():
            raise SystemExit("Models not found. Run 'python train.py' first.")
        self.results = json.loads((ROOT / "models" / "results.json").read_text())
        self.classical = {
            (p, m): joblib.load(ROOT / "models" / f"{p}_{m}.joblib")
            for p in PROPERTIES for m in MODELS
        }
        self.lookup = {p: self._build_lookup(p) for p in PROPERTIES}

    def _build_lookup(self, prop: str) -> dict[tuple[tuple[str, float], ...], tuple[float, str]]:
        _, y, formulas = load_split_data(prop)
        tr, va, te = split(len(y))
        table = {}
        for name, idx in (("training", tr), ("validation", va), ("test", te)):
            for i in idx:
                table[composition_key(formulas[i])] = (float(y[i]), name)
        return table

    def parse_cif_to_description(self, cif_content: str) -> dict:
        """Parse a CIF file string and return structure metadata + crystal text description."""
        return parse_cif(cif_content)

    def _optional_hf_rows(
        self, prop: str, formula: str, modality: str = "composition",
        cif_text: str = "", description: str = "", shots: int = 5,
    ) -> list[dict]:
        rows = []
        norm_formula = canonical_formula(formula)
        target_input = formula
        used_modality = "composition"
        if modality == "cif" and cif_text:
            target_input = cif_text
            used_modality = "cif"
        elif description:
            target_input = description
            used_modality = "description"

        if (ROOT / "llm_models" / f"{prop}_llmprop" / "head.pt").exists():
            path = ROOT / "llm_results" / f"{prop}_llmprop.json"
            stats = json.loads(path.read_text()) if path.exists() else None
            try:
                import llmprop_run
                val = sanitize_prediction(prop, llmprop_run.predict(prop, norm_formula))
                rows.append({
                    "key": "llmprop_hf",
                    "model": "LLM-Prop (our version)",
                    "family": "Task-Specific LM (35M)",
                    "input_used": "Canonical Formula",
                    "value": val,
                    "stats": stats,
                    "note": class_note(prop, val),
                    "raw_reply": "",
                })
            except Exception as e:
                log.exception("LLM-Prop HF failed")
                rows.append({
                    "key": "llmprop_hf", "model": "LLM-Prop (our version)",
                    "family": "Task-Specific LM (35M)", "input_used": "Canonical Formula",
                    "value": None, "stats": stats, "note": f"could not run: {type(e).__name__}", "raw_reply": "",
                })

        if (ROOT / "llm_models" / f"{prop}_t5" / "head.pt").exists():
            path = ROOT / "llm_results" / f"{prop}_finetune.json"
            stats = json.loads(path.read_text()) if path.exists() else None
            try:
                import llm_predict
                raw_t5 = llm_predict.t5(prop, norm_formula)
                val = sanitize_prediction(prop, raw_t5) if raw_t5 is not None else None
                rows.append({
                    "key": "t5_hf", "model": "T5-small (fine-tuned)",
                    "family": "Task-Specific LM (35M)", "input_used": "Canonical Formula",
                    "value": val, "stats": stats, "note": class_note(prop, val), "raw_reply": "",
                })
            except Exception as e:
                log.exception("T5 HF failed")
                rows.append({
                    "key": "t5_hf", "model": "T5-small (fine-tuned)",
                    "family": "Task-Specific LM (35M)", "input_used": "Canonical Formula",
                    "value": None, "stats": stats, "note": f"could not run: {type(e).__name__}", "raw_reply": "",
                })

        qwen_path = ROOT / "llm_results" / f"{prop}_fewshot.json"
        qwen_stats = json.loads(qwen_path.read_text()) if qwen_path.exists() else None
        if qwen_stats and qwen_stats.get("trial"):
            qwen_stats = None
        try:
            import llm_predict
            raw_val, raw_reply = llm_predict.qwen(
                prop, target_input, modality=used_modality, shots=shots, return_raw=True
            )
            val = sanitize_prediction(prop, raw_val) if raw_val is not None else None
            note = class_note(prop, val) if val is not None else "no valid number in reply"
            rows.append({
                "key": "qwen_fewshot", "model": f"Qwen2.5-0.5B ({shots}-shot, {used_modality})",
                "family": "General-Purpose LLM", "input_used": f"Table 4 JSON ({used_modality})",
                "value": val, "stats": qwen_stats, "note": note, "raw_reply": raw_reply,
            })
        except Exception as e:
            log.exception("Qwen HF failed")
            rows.append({
                "key": "qwen_fewshot", "model": f"Qwen2.5-0.5B ({shots}-shot, {used_modality})",
                "family": "General-Purpose LLM", "input_used": f"Table 4 JSON ({used_modality})",
                "value": None, "stats": qwen_stats, "note": f"could not run: {type(e).__name__}", "raw_reply": "",
            })
        return rows

    def predict(
        self,
        formula: str | None = None,
        cif_file_content: str | None = None,
        description: str | None = None,
        property_name: str = "band_gap",
        include_hf_llms: bool = False,
    ) -> dict:
        """Accept composition, CIF, and/or crystal description and return benchmark predictions."""
        prop = property_name if property_name in PROPERTIES else "band_gap"
        info = PROPERTIES[prop]
        task = info["task"]
        is_cls = task == "classification"
        unit = info["unit"]
        cif_meta = None
        generated_description = ""
        cleaned_cif = ""

        if cif_file_content and cif_file_content.strip():
            cif_meta = self.parse_cif_to_description(cif_file_content)
            generated_description = cif_meta["description"]
            cleaned_cif = cif_meta.get("cleaned_cif", "")
            if not formula or not formula.strip():
                formula = cif_meta["formula"]
            if not description or not description.strip():
                description = generated_description

        if not formula or not formula.strip():
            return {
                "status": "failed",
                "error": "Provide a chemical formula, a composition file, or a CIF crystal structure file.",
            }

        canonical_disp, comp_dict = normalize_formula(formula.strip())
        crabnet_formula = canonical_formula(canonical_disp)
        total_atoms = sum(comp_dict.values()) or 1.0
        comp_breakdown = [
            {"element": el, "count": round(amt, 4), "fraction": round(amt / total_atoms, 4)}
            for el, amt in sorted(comp_dict.items(), key=lambda kv: -kv[1])
        ]
        molar_mass = sum(
            float(ELEMENTS.loc[el, "AtomicWeight"]) * amt
            for el, amt in comp_dict.items() if el in ELEMENTS.index
        )

        prop_stats = self.results["properties"][prop]["models"]
        rows = []

        # 1. Classical ML Baselines (Random Forest, XGBoost, SVR/SVC)
        x = featurize(canonical_disp).reshape(1, -1)
        for key in MODELS:
            model = self.classical[prop, key]
            raw_val = float(model.predict_proba(x)[0][1] if is_cls else model.predict(x)[0])
            val = sanitize_prediction(prop, raw_val)
            detail = f"{class_note(prop, val)} · 113 Magpie features" if is_cls else "113 Magpie features (composition)"
            rows.append({
                "key": key,
                "model": model_label(prop, key),
                "family": MODEL_META[key]["family"],
                "input_used": MODEL_META[key]["input"],
                "value": val,
                "stats": prop_stats.get(key),
                "note": detail,
                "raw_reply": "",
            })

        # 2. CrabNet Composition Self-Attention
        if (ROOT / "models" / f"{prop}_crabnet.pt").exists():
            val = sanitize_prediction(prop, predict_crabnet(prop, canonical_disp))
            detail = f"{class_note(prop, val)} · Element self-attention" if is_cls else "Element self-attention (composition)"
            rows.append({
                "key": "crabnet",
                "model": BENCHMARK_MODELS["crabnet"],
                "family": MODEL_META["crabnet"]["family"],
                "input_used": MODEL_META["crabnet"]["input"],
                "value": val,
                "stats": prop_stats.get("crabnet"),
                "note": detail,
                "raw_reply": "",
            })

        # 3. LLM-Prop Compact Text Transformer (evaluated on canonical formula prompt matching training distribution)
        desc_text = (description or "").strip()
        if (ROOT / "models" / f"{prop}_textprop.pt").exists():
            val = sanitize_prediction(prop, predict_textprop(prop, crabnet_formula, ""))
            detail = f"{class_note(prop, val)} · Compact [CLS] transformer" if is_cls else "Compact [CLS] transformer (canonical formula)"
            rows.append({
                "key": "textprop",
                "model": BENCHMARK_MODELS["textprop"],
                "family": MODEL_META["textprop"]["family"],
                "input_used": "Formula Prompt (Canonical)" if not desc_text else "Canonical Prompt + CIF Context",
                "value": val,
                "stats": prop_stats.get("textprop"),
                "note": detail,
                "raw_reply": "",
            })

        # 4. Optional HuggingFace LLM models
        modality = "cif" if cleaned_cif else ("description" if desc_text else "composition")
        if include_hf_llms and HAS_HF:
            rows.extend(
                self._optional_hf_rows(
                    prop, canonical_disp, modality=modality, cif_text=cleaned_cif, description=desc_text
                )
            )

        # 5. Unified Ensemble Prediction (accuracy-squared weighting favors strongest benchmarked models)
        weighted_vals, weights = [], []
        for r in rows:
            st = r.get("stats") or {}
            if r["value"] is None:
                continue
            if is_cls and st.get("roc_auc", 0) > 0.5:
                w = float(st["roc_auc"] - 0.5) ** 2
                weighted_vals.append(r["value"] * w)
                weights.append(w)
            elif not is_cls and st.get("mae", 0) > 0:
                r2_factor = max(float(st.get("r2", 0.1)), 0.05)
                w = (r2_factor / float(st["mae"])) ** 2
                weighted_vals.append(r["value"] * w)
                weights.append(w)

        raw_vals = [r["value"] for r in rows if r["value"] is not None]
        if weighted_vals:
            ensemble_val = float(sum(weighted_vals) / sum(weights))
        else:
            ensemble_val = float(np.mean(raw_vals)) if raw_vals else None
        spread = float(np.std(raw_vals)) if len(raw_vals) > 1 else 0.0

        known = self.lookup[prop].get(composition_key(canonical_disp))
        if known:
            known_val = float(known[0]) if is_cls else real_units(prop, known[0])
            ens_err = abs(ensemble_val - known_val) if ensemble_val is not None else None
            known_info = {
                "value": known_val,
                "split": known[1],
                "label": class_note(prop, known_val) if is_cls else None,
                "ensemble_abs_error": round(ens_err, 4) if ens_err is not None else None,
                "ensemble_matches": ((ensemble_val >= 0.5) == (known_val >= 0.5)) if (is_cls and ensemble_val is not None) else None,
            }
            for r in rows:
                if r["value"] is not None:
                    if is_cls:
                        matched = (r["value"] >= 0.5) == (known_val >= 0.5)
                        r["note"] = f"{r['note']} · {'Matches DFT' if matched else 'Differs from DFT'}"
                    else:
                        r["note"] = f"{r['note']} · |Δ| = {abs(r['value'] - known_val):.3f} {unit}"
        else:
            known_info = None

        predictions_dict = {
            r["key"]: {
                "model": r["model"],
                "value": round(r["value"], 4) if r["value"] is not None else None,
                "unit": unit,
                "r2": round(r["stats"]["r2"], 4) if r.get("stats") and "r2" in r["stats"] else None,
                "mad_mae": round(r["stats"]["mad_mae"], 3) if r.get("stats") and "mad_mae" in r["stats"] else None,
                "roc_auc": round(r["stats"]["roc_auc"], 4) if r.get("stats") and "roc_auc" in r["stats"] else None,
                "accuracy": round(r["stats"]["accuracy"], 4) if r.get("stats") and "accuracy" in r["stats"] else None,
                "note": r["note"],
            }
            for r in rows
        }

        paper_prompt_target = cleaned_cif if modality == "cif" else (desc_text if modality == "description" else crabnet_formula)
        paper_prompt_preview = build_prompt_text(prop, paper_prompt_target, modality=modality, shots=5)

        return {
            "status": "success",
            "property": prop,
            "property_name": info["name"],
            "task": task,
            "unit": unit,
            "formula": canonical_disp,
            "canonical_formula": crabnet_formula,
            "molar_mass": round(molar_mass, 3),
            "inputs_received": {
                "formula": canonical_disp,
                "canonical_formula": crabnet_formula,
                "cif_provided": cif_meta is not None,
                "description": desc_text or None,
                "prompt_preview": format_material_prompt(canonical_disp, desc_text),
                "paper_prompt_preview": paper_prompt_preview,
            },
            "cif_metadata": cif_meta,
            "generated_description_from_cif": generated_description or None,
            "composition_breakdown": comp_breakdown,
            "rows": rows,
            "predictions": predictions_dict,
            "ensemble_prediction": {
                "final_value": round(ensemble_val, 4) if ensemble_val is not None else None,
                "spread_std": round(spread, 4),
                "unit": unit,
                "label": class_note(prop, ensemble_val) if is_cls else None,
                "method": (
                    "ROC-AUC² weighted probability ensemble (CrabNet + Classical ML + LLM-Prop Compact)"
                    if is_cls else
                    "Accuracy-weighted ensemble ((R²/MAE)² across CrabNet + Classical ML + LLM-Prop Compact)"
                ),
            },
            "known": known_info,
        }

    def predict_batch(self, items: list[dict], property_name: str = "band_gap",
                      include_hf_llms: bool = False) -> dict:
        """Run predictions for a list of parsed composition file records."""
        prop = property_name if property_name in PROPERTIES else "band_gap"
        info = PROPERTIES[prop]
        results = []
        abs_errors = []
        for item in items:
            res = self.predict(
                formula=item["formula"],
                description=item.get("description") or None,
                property_name=prop,
                include_hf_llms=include_hf_llms,
            )
            res["material_id"] = item.get("material_id", "")
            res["file_target"] = item.get("target")
            if item.get("target") is not None and res["ensemble_prediction"]["final_value"] is not None:
                err = abs(res["ensemble_prediction"]["final_value"] - float(item["target"]))
                res["abs_error"] = round(err, 4)
                abs_errors.append(err)
            results.append(res)

        return {
            "status": "success",
            "property": prop,
            "property_name": info["name"],
            "task": info["task"],
            "unit": info["unit"],
            "count": len(results),
            "batch_mae": round(float(np.mean(abs_errors)), 4) if abs_errors else None,
            "items": results,
        }

    def test_predictions_table(self, prop: str) -> list[dict]:
        """Compute batch test-split predictions vs actual targets for CSV download."""
        prop = prop if prop in PROPERTIES else "band_gap"
        info = PROPERTIES[prop]
        is_cls = info["task"] == "classification"
        X, y, formulas = load_split_data(prop)
        _, _, test_idx = split(len(y))
        test_formulas = formulas[test_idx]
        y_test = y[test_idx]

        # Vectorized predictions for classical ML
        cols = {}
        for key in MODELS:
            m = self.classical[prop, key]
            raw = m.predict_proba(X[test_idx])[:, 1] if is_cls else m.predict(X[test_idx])
            cols[key] = [sanitize_prediction(prop, v) for v in raw]

        # Vectorized CrabNet & TextProp predictions
        if (ROOT / "models" / f"{prop}_crabnet.pt").exists():
            from crabnet_model import _predict_batches, encode_compositions, load_crabnet
            cm, cmean, cstd, ctask = load_crabnet(prop)
            e_ids, e_feats, fracs = encode_compositions(test_formulas)
            cols["crabnet"] = [
                sanitize_prediction(prop, v)
                for v in _predict_batches(cm, e_ids, e_feats, fracs, cmean, cstd, task=ctask)
            ]

        if (ROOT / "models" / f"{prop}_textprop.pt").exists():
            from text_prop_model import _predict_batches as _tp_pred, format_material_prompt, load_textprop, tokenize_texts
            tm, tmean, tstd, ttask = load_textprop(prop)
            prompts = [format_material_prompt(canonical_formula(str(f))) for f in test_formulas]
            tids, tmask = tokenize_texts(prompts)
            cols["textprop"] = [
                sanitize_prediction(prop, v)
                for v in _tp_pred(tm, tids, tmask, tmean, tstd, task=ttask)
            ]

        prop_stats = self.results["properties"][prop]["models"]
        weights = {}
        for k in cols:
            st = prop_stats.get(k) or {}
            if is_cls and st.get("roc_auc", 0) > 0.5:
                weights[k] = float(st["roc_auc"] - 0.5) ** 2
            elif not is_cls and st.get("mae", 0) > 0:
                weights[k] = (max(float(st.get("r2", 0.1)), 0.05) / float(st["mae"])) ** 2
            else:
                weights[k] = 1.0
        w_sum = sum(weights.values()) or 1.0

        rows = []
        for idx_pos, (orig_i, formula, target_raw) in enumerate(zip(test_idx, test_formulas, y_test)):
            actual = float(target_raw) if is_cls else real_units(prop, float(target_raw))
            ens = sum(cols[k][idx_pos] * weights[k] for k in cols) / w_sum
            row = {
                "sample_index": int(orig_i),
                "formula": str(formula),
                "actual_target": round(actual, 4),
                "unit": info["unit"],
                "ensemble_pred": round(ens, 4),
            }
            for k in ("rf", "xgb", "svr", "crabnet", "textprop"):
                if k in cols:
                    row[f"{k}_pred"] = round(cols[k][idx_pos], 4)
            rows.append(row)
        return rows
