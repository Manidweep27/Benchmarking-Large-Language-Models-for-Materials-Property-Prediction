"""Flask web application and REST API for MatBench Lite.

Integrates the unified MaterialsPropertyPredictor (CrabNet + Classical ML +
LLM-Prop Compact) with multi-format input support (Composition formula,
CIF crystal structure file, Composition batch file, Crystal Text Description)
and both regression and binary classification (is_metal).
"""
from __future__ import annotations

import csv
from functools import lru_cache
import io
import json
from pathlib import Path

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from config import BENCHMARK_MODELS, MODEL_META, PAPER_BENCHMARKS, PROPERTIES, model_label
from input_parsers import parse_cif, parse_composition_file
from predictor_api import HAS_HF, MaterialsPropertyPredictor, real_units
from train import split

ROOT = Path(__file__).parent
SAMPLES_DIR = ROOT / "samples"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB max upload


@app.after_request
def add_cors_headers(response):
    if request.path.startswith("/api/") or request.path.startswith("/samples/"):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
    return response

PREDICTOR = MaterialsPropertyPredictor()

SAMPLE_FILES = [
    {"name": "sample_GaAs.cif", "label": "GaAs (Zincblende CIF)", "kind": "cif"},
    {"name": "sample_LiFePO4.cif", "label": "LiFePO4 (Olivine CIF)", "kind": "cif"},
    {"name": "sample_SiO2.cif", "label": "SiO2 (Quartz CIF)", "kind": "cif"},
    {"name": "sample_compositions.csv", "label": "Materials Dataset (CSV)", "kind": "comp"},
    {"name": "sample_compositions.txt", "label": "Formula List (TXT)", "kind": "comp"},
]


def _read_uploaded_text(file_storage) -> str:
    raw = file_storage.read()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


@app.route("/", methods=["GET", "POST"])
def predict():
    formula = request.form.get("formula", "").strip()
    description = request.form.get("description", "").strip()
    prop = request.form.get("property", "band_gap")
    if prop not in PROPERTIES:
        prop = "band_gap"
    input_mode = request.form.get("input_mode", "composition")
    use_llm = HAS_HF and ("llm" in request.form)
    try:
        shots = max(0, min(10, int(request.form.get("shots", 5))))
    except (TypeError, ValueError):
        shots = 5

    result = None
    batch_result = None
    error = None
    uploaded_cif_name = ""

    if request.method == "POST":
        try:
            cif_file = request.files.get("cif_file")
            comp_file = request.files.get("composition_file")
            cif_text = request.form.get("cif_content", "").strip()
            comp_text = request.form.get("composition_content", "").strip()
            comp_filename = request.form.get("composition_filename", "").strip()

            if cif_file and cif_file.filename:
                cif_text = _read_uploaded_text(cif_file)
                uploaded_cif_name = cif_file.filename
                input_mode = "cif"

            if comp_file and comp_file.filename:
                comp_text = _read_uploaded_text(comp_file)
                comp_filename = comp_file.filename
                input_mode = "composition_file"

            if input_mode == "composition_file" and comp_text:
                items = parse_composition_file(comp_text, comp_filename)
                if len(items) == 1:
                    item = items[0]
                    formula = item["formula"]
                    if item["description"] and not description:
                        description = item["description"]
                    result = PREDICTOR.predict(
                        formula=formula,
                        description=description,
                        property_name=prop,
                        include_hf_llms=use_llm,
                        shots=shots,
                    )
                    result["file_target"] = item.get("target")
                    result["source_mode"] = f"Composition file ({comp_filename or 'uploaded'})"
                else:
                    batch_result = PREDICTOR.predict_batch(
                        items,
                        property_name=prop,
                        include_hf_llms=use_llm,
                    )
                    batch_result["source_file"] = comp_filename or "uploaded file"
            elif cif_text:
                result = PREDICTOR.predict(
                    formula=formula or None,
                    cif_file_content=cif_text,
                    description=description or None,
                    property_name=prop,
                    include_hf_llms=use_llm,
                    shots=shots,
                )
                formula = result["formula"]
                if not description and result.get("generated_description_from_cif"):
                    description = result["generated_description_from_cif"]
                result["source_mode"] = f"CIF structure ({uploaded_cif_name or 'CIF input'})"
            else:
                result = PREDICTOR.predict(
                    formula=formula,
                    description=description or None,
                    property_name=prop,
                    include_hf_llms=use_llm,
                    shots=shots,
                )
                if result.get("status") == "failed":
                    error = result.get("error", "Prediction failed.")
                    result = None
                else:
                    formula = result["formula"]
                    result["source_mode"] = "Composition formula"
        except ValueError as e:
            error = str(e)
        except Exception as e:
            app.logger.exception("Prediction error")
            error = f"Could not process input: {e}"

    api_json = None
    if result:
        api_json = json.dumps({
            "status": result["status"],
            "property": result["property"],
            "task": result["task"],
            "unit": result["unit"],
            "inputs_received": result["inputs_received"],
            "generated_description_from_cif": result["generated_description_from_cif"],
            "predictions": result["predictions"],
            "ensemble_prediction": result["ensemble_prediction"],
        }, indent=2)

    return render_template(
        "predict.html",
        has_llm=HAS_HF,
        use_llm=use_llm,
        shots=shots,
        properties=PROPERTIES,
        prop=prop,
        formula=formula,
        description=description,
        input_mode=input_mode,
        result=result,
        batch_result=batch_result,
        api_json=api_json,
        error=error,
        samples=SAMPLE_FILES,
    )


@lru_cache(maxsize=4)
def _load_materials_table(prop: str) -> list[dict]:
    df = pd.read_csv(ROOT / "data" / f"{prop}.csv")
    tr, va, te = split(len(df))
    split_names = [""] * len(df)
    for name, idx in (("training", tr), ("validation", va), ("test", te)):
        for i in idx:
            split_names[i] = name
    is_log = PROPERTIES[prop]["log10"]
    is_cls = PROPERTIES[prop]["task"] == "classification"
    records = []
    for i, (formula, target) in enumerate(zip(df.formula.astype(str), df.target)):
        val = float(target) if is_cls else (10 ** float(target) if is_log else float(target))
        records.append({
            "formula": formula,
            "value": round(val, 4),
            "split": split_names[i],
        })
    return records


@app.get("/api/health")
def api_health():
    results = json.loads((ROOT / "models" / "results.json").read_text())
    return jsonify({
        "status": "ok",
        "has_hf_llms": HAS_HF,
        "machine": results.get("machine"),
        "properties": list(PROPERTIES.keys()),
    })


@app.get("/api/properties")
def api_properties():
    return jsonify([
        {"key": k, "name": p["name"], "unit": p["unit"], "log10": p["log10"], "task": p["task"]}
        for k, p in PROPERTIES.items()
    ])


@app.get("/api/samples")
def api_samples():
    return jsonify(SAMPLE_FILES)


@app.get("/api/benchmarks")
def api_benchmarks():
    prop = request.args.get("property", "band_gap")
    if prop not in PROPERTIES:
        prop = "band_gap"
    results = json.loads((ROOT / "models" / "results.json").read_text())
    entry = results["properties"][prop]
    labels = {k: model_label(prop, k) for k in BENCHMARK_MODELS}
    llm = [json.loads(f.read_text()) for f in sorted((ROOT / "llm_results").glob(f"{prop}_*.json"))]
    return jsonify({
        "property": prop,
        "property_name": PROPERTIES[prop]["name"],
        "task": PROPERTIES[prop]["task"],
        "unit": PROPERTIES[prop]["unit"],
        "log10": PROPERTIES[prop]["log10"],
        "machine": results.get("machine"),
        "entry": entry,
        "models": labels,
        "model_meta": MODEL_META,
        "llm": llm,
        "paper_rows": PAPER_BENCHMARKS.get(prop, []),
    })


@app.get("/api/materials")
def api_materials():
    prop = request.args.get("property", "band_gap")
    if prop not in PROPERTIES:
        prop = "band_gap"
    search = request.args.get("search", "").strip()[:50]
    rows = _load_materials_table(prop)
    if search:
        filtered = [r for r in rows if search in r["formula"]]
    else:
        filtered = rows
    filtered_sorted = sorted(filtered, key=lambda r: (len(r["formula"]), r["formula"]))
    return jsonify({
        "property": prop,
        "unit": PROPERTIES[prop]["unit"],
        "task": PROPERTIES[prop]["task"],
        "total": len(filtered),
        "rows": filtered_sorted[:50],
    })


@app.post("/api/cif")
def api_cif():
    """Parse an uploaded or JSON-posted CIF file and return formula, lattice, and crystal text."""
    try:
        if request.files.get("file"):
            content = _read_uploaded_text(request.files["file"])
        else:
            payload = request.get_json(silent=True) or {}
            content = str(payload.get("content", ""))
        return jsonify(parse_cif(content))
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.post("/api/predict")
def api_predict():
    """Unified JSON/multipart prediction endpoint (Welcome_To_Colab.ipynb Section 6)."""
    try:
        if request.is_json:
            payload = request.get_json(silent=True) or {}
            prop = payload.get("property", "band_gap")
            include_hf = bool(payload.get("include_hf_llms", payload.get("include_llms", False)))
            try:
                shots = max(0, min(10, int(payload.get("shots", 5))))
            except (TypeError, ValueError):
                shots = 5
            comp_file_content = payload.get("composition_file_content")
            if comp_file_content:
                items = parse_composition_file(str(comp_file_content), str(payload.get("filename", "")))
                batch = PREDICTOR.predict_batch(items, property_name=prop, include_hf_llms=include_hf)
                batch["source_file"] = str(payload.get("filename", "") or "uploaded file")
                return jsonify(batch)
            res = PREDICTOR.predict(
                formula=payload.get("formula"),
                cif_file_content=payload.get("cif_file_content"),
                description=payload.get("description"),
                property_name=prop,
                include_hf_llms=include_hf,
                shots=shots,
            )
            if res.get("status") == "failed":
                return jsonify(res), 400
            if payload.get("cif_file_content"):
                res["source_mode"] = "CIF structure"
            elif payload.get("description"):
                res["source_mode"] = "Formula + Crystal Text"
            else:
                res["source_mode"] = "Composition formula"
            return jsonify(res)

        prop = request.form.get("property", "band_gap")
        include_hf = request.form.get("include_hf_llms", "").lower() in ("1", "true", "yes")
        try:
            shots = max(0, min(10, int(request.form.get("shots", 5))))
        except (TypeError, ValueError):
            shots = 5
        comp_file = request.files.get("composition_file")
        if comp_file and comp_file.filename:
            items = parse_composition_file(_read_uploaded_text(comp_file), comp_file.filename)
            batch = PREDICTOR.predict_batch(items, property_name=prop, include_hf_llms=include_hf)
            batch["source_file"] = comp_file.filename
            return jsonify(batch)
        cif_file = request.files.get("cif_file")
        cif_text = _read_uploaded_text(cif_file) if (cif_file and cif_file.filename) else request.form.get("cif_file_content")
        res = PREDICTOR.predict(
            formula=request.form.get("formula"),
            cif_file_content=cif_text,
            description=request.form.get("description"),
            property_name=prop,
            include_hf_llms=include_hf,
            shots=shots,
        )
        if res.get("status") == "failed":
            return jsonify(res), 400
        res["source_mode"] = f"CIF structure ({cif_file.filename})" if (cif_file and cif_file.filename) else "Composition formula"
        return jsonify(res)
    except ValueError as e:
        return jsonify(status="failed", error=str(e)), 400


@app.get("/samples/<path:filename>")
def download_sample(filename: str):
    """Serve sample CIF and composition files for downloading or UI prefill."""
    return send_from_directory(SAMPLES_DIR, filename, as_attachment=request.args.get("download") == "1")


@app.get("/download/dataset/<prop>")
def download_dataset(prop: str):
    """Download train/val/test/all split CSV (supports ?split=train&limit=1000)."""
    if prop not in PROPERTIES:
        return jsonify(error="Unknown property"), 404
    split_name = request.args.get("split", "train").lower()
    limit = request.args.get("limit", type=int)

    df = pd.read_csv(ROOT / "data" / f"{prop}.csv")
    tr, va, te = split(len(df))
    split_map = {"train": tr, "val": va, "test": te}
    if split_name in split_map:
        indices = split_map[split_name]
        labels = [split_name] * len(indices)
    else:
        split_name = "all"
        tag = {}
        for i in tr:
            tag[int(i)] = "train"
        for i in va:
            tag[int(i)] = "val"
        for i in te:
            tag[int(i)] = "test"
        indices = list(range(len(df)))
        labels = [tag[i] for i in indices]

    if limit and limit > 0:
        indices = indices[:limit]
        labels = labels[:limit]

    info = PROPERTIES[prop]
    is_cls = info["task"] == "classification"
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["sample_index", "formula", "target_raw", "target_display", "unit", "split"])
    for idx_i, lbl in zip(indices, labels):
        raw_t = float(df.iloc[idx_i]["target"])
        disp_t = raw_t if is_cls else real_units(prop, raw_t)
        writer.writerow([int(idx_i), df.iloc[idx_i]["formula"], raw_t, round(disp_t, 6), info["unit"], lbl])

    fname = f"{prop}_{split_name}_{len(indices)}.csv"
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={fname}"},
    )


@app.get("/download/results/<prop>")
def download_results(prop: str):
    """Download benchmark evaluation metrics for all local & LLM models as CSV or JSON."""
    if prop not in PROPERTIES:
        return jsonify(error="Unknown property"), 404
    fmt_kind = request.args.get("format", "csv").lower()
    results = json.loads((ROOT / "models" / "results.json").read_text())
    entry = results["properties"][prop]
    llm = [json.loads(f.read_text()) for f in sorted((ROOT / "llm_results").glob(f"{prop}_*.json"))]

    if fmt_kind == "json":
        payload = {
            "property": prop,
            "property_info": PROPERTIES[prop],
            "machine": results["machine"],
            "benchmark": entry,
            "llm_evaluations": llm,
        }
        return Response(
            json.dumps(payload, indent=2),
            mimetype="application/json",
            headers={"Content-Disposition": f"attachment; filename={prop}_benchmark_results.json"},
        )

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "property", "model", "family", "method_or_input", "mae", "rmse", "r2", "mad_mae",
        "roc_auc", "accuracy", "train_s", "infer_s_per_1000", "ram_mb", "vram_mb",
        "size_mb", "params_m", "hardware",
    ])
    for key, m in entry["models"].items():
        writer.writerow([
            prop, model_label(prop, key), MODEL_META.get(key, {}).get("family", ""),
            MODEL_META.get(key, {}).get("input", ""),
            m.get("mae", ""), m.get("rmse", ""), m.get("r2", ""), m.get("mad_mae", ""),
            m.get("roc_auc", ""), m.get("accuracy", ""),
            m.get("train_s", ""), m.get("infer_s_per_1000", ""), m.get("ram_mb", ""), "",
            m.get("size_mb", ""), m.get("params_m", ""), results["machine"],
        ])
    for r in llm:
        writer.writerow([
            prop, r.get("model", ""), "LLM4Mat GPU Eval", r.get("method", ""),
            r.get("mae", ""), r.get("rmse", ""), r.get("r2", ""), r.get("mad_mae", ""),
            r.get("roc_auc", ""), r.get("accuracy", ""),
            r.get("train_s", ""), r.get("infer_s_per_1000", ""), "", r.get("vram_mb", ""),
            r.get("size_mb", ""), r.get("params_m", ""), r.get("hardware", ""),
        ])

    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={prop}_benchmark_results.csv"},
    )


@app.get("/download/predictions/<prop>")
def download_predictions(prop: str):
    """Download per-sample test split predictions vs actual DFT targets as CSV."""
    if prop not in PROPERTIES:
        return jsonify(error="Unknown property"), 404
    rows = PREDICTOR.test_predictions_table(prop)
    buf = io.StringIO()
    if rows:
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={prop}_test_predictions.csv"},
    )


@app.route("/compare")
def compare():
    prop = request.args.get("property", "band_gap")
    if prop not in PROPERTIES:
        prop = "band_gap"
    task = PROPERTIES[prop]["task"]
    results = json.loads((ROOT / "models" / "results.json").read_text())
    entry = results["properties"][prop]

    if task == "classification":
        chart_specs = (
            ("Accuracy: ROC AUC (higher is better)", "roc_auc"),
            ("Accuracy: Classification Accuracy (higher is better)", "accuracy"),
            ("Training time in seconds (lower is better)", "train_s"),
            ("Prediction time, seconds per 1,000 samples (lower is better)", "infer_s_per_1000"),
            ("Model size in MB (lower is better)", "size_mb"),
        )
    else:
        chart_specs = (
            ("Accuracy: MAD:MAE (higher is better)", "mad_mae"),
            ("Accuracy: R² Score (higher is better)", "r2"),
            ("Training time in seconds (lower is better)", "train_s"),
            ("Prediction time, seconds per 1,000 samples (lower is better)", "infer_s_per_1000"),
            ("Model size in MB (lower is better)", "size_mb"),
        )

    charts = []
    for title, field in chart_specs:
        vals = [max(0.0, float(m.get(field) or 0.0)) for m in entry["models"].values()]
        top = max(vals) or 1.0
        charts.append((
            title,
            [
                (model_label(prop, k), float(m.get(field) or 0.0), 100.0 * max(0.0, float(m.get(field) or 0.0)) / top)
                for k, m in entry["models"].items()
            ],
        ))

    labels = {k: model_label(prop, k) for k in BENCHMARK_MODELS}
    llm = [json.loads(f.read_text()) for f in sorted((ROOT / "llm_results").glob(f"{prop}_*.json"))]
    return render_template(
        "compare.html",
        llm=llm,
        properties=PROPERTIES,
        prop=prop,
        task=task,
        entry=entry,
        models=labels,
        model_meta=MODEL_META,
        charts=charts,
        paper_rows=PAPER_BENCHMARKS.get(prop, []),
        machine=results["machine"],
    )


@app.route("/about")
def about():
    results = json.loads((ROOT / "models" / "results.json").read_text())
    return render_template("about.html", properties=PROPERTIES, results=results["properties"])


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
