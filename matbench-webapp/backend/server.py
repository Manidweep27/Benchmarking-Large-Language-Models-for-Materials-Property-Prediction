"""Flask REST API used by the React frontend."""
from flask import Flask, jsonify, request

import predictor
from cif import read_cif
from config import PROPERTIES
from db import connect

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # CIF uploads are small text files


def chosen_property(value):
    return value if value in PROPERTIES else "band_gap"


@app.get("/api/properties")
def properties():
    return jsonify([
        {"key": k, "name": p["name"], "unit": p["unit"], "task": p["task"]}
        for k, p in PROPERTIES.items()
    ])


@app.post("/api/cif")
def cif():
    data = request.get_json(silent=True) or {}
    try:
        return jsonify(read_cif(str(data.get("content", ""))))
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    formula = str(data.get("formula", "")).strip()
    prop = chosen_property(data.get("property"))
    modality = str(data.get("modality", "composition")).strip().lower()
    cif_text = str(data.get("cif_text", "") or "")
    description = str(data.get("description", "") or "")
    shots = 0 if str(data.get("shots", 5)) == "0" else 5

    try:
        key = predictor.composition_key(formula)
    except ValueError as e:
        return jsonify(error=str(e)), 400

    prompt_preview, _, used_modality = predictor.build_llm_prompt(
        prop, formula, modality=modality, cif_text=cif_text, description=description, shots=shots
    )

    rows = predictor.predict_ml(prop, formula)
    if data.get("include_llms") and predictor.HAS_LLM:
        rows += predictor.predict_llm(
            prop, formula, modality=used_modality, cif_text=cif_text,
            description=description, shots=shots
        )

    with connect() as con:
        scores = {s["model_key"]: s for s in con.execute(
            "SELECT model_key, r2, roc_auc, size_mb FROM model_scores WHERE property = %s", (prop,))}
        known = con.execute(
            "SELECT value, split FROM materials WHERE property = %s AND comp_key = %s LIMIT 1",
            (prop, key)).fetchone()
        saved = con.execute("INSERT INTO predictions (formula, property) VALUES (%s, %s) RETURNING id",
                            (formula, prop)).fetchone()
        for row in rows:
            con.execute(
                "INSERT INTO prediction_results (prediction_id, model_name, value, note, raw_reply) "
                "VALUES (%s, %s, %s, %s, %s)",
                (saved["id"], row["model"], row["value"], row["note"], row.get("raw_reply", "")),
            )

    for row in rows:
        score = scores.get(row["key"], {})
        row["r2"] = score.get("r2")
        row["roc_auc"] = score.get("roc_auc")
        row["size_mb"] = score.get("size_mb")

    return jsonify(
        formula=formula,
        property=prop,
        task=PROPERTIES[prop]["task"],
        unit=PROPERTIES[prop]["unit"],
        modality=used_modality,
        shots=shots,
        prompt_preview=prompt_preview,
        rows=rows,
        known=known,
    )


@app.get("/api/scores")
def scores():
    prop = chosen_property(request.args.get("property"))
    task = PROPERTIES[prop]["task"]
    order_ours = "roc_auc DESC NULLS LAST" if task == "classification" else "mad_mae DESC NULLS LAST"
    order_paper = "roc_auc DESC NULLS LAST" if task == "classification" else "mad_mae DESC NULLS LAST"
    with connect() as con:
        ours = con.execute(
            f"SELECT * FROM model_scores WHERE property = %s ORDER BY {order_ours}", (prop,)
        ).fetchall()
        paper = con.execute(
            f"SELECT modality, model_name, mad_mae, mae, roc_auc, note FROM paper_scores "
            f"WHERE property = %s ORDER BY {order_paper}", (prop,)
        ).fetchall()
    return jsonify(ours=ours, paper=paper, task=task)


@app.get("/api/history")
def history():
    with connect() as con:
        items = con.execute("SELECT id, formula, property, created_at FROM predictions "
                            "ORDER BY id DESC LIMIT 20").fetchall()
        for item in items:
            item["created_at"] = item["created_at"].isoformat()
            item["results"] = con.execute(
                "SELECT model_name, value, note, raw_reply FROM prediction_results "
                "WHERE prediction_id = %s ORDER BY id", (item["id"],)).fetchall()
    return jsonify(items)


@app.delete("/api/history/<int:prediction_id>")
def delete_history(prediction_id):
    with connect() as con:
        con.execute("DELETE FROM predictions WHERE id = %s", (prediction_id,))
    return "", 204


@app.get("/api/materials")
def materials():
    prop = chosen_property(request.args.get("property"))
    search = request.args.get("search", "").strip()[:50]
    with connect() as con:
        total = con.execute("SELECT count(*) AS n FROM materials WHERE property = %s AND "
                            "(%s = '' OR strpos(formula, %s) > 0)",
                            (prop, search, search)).fetchone()["n"]
        rows = con.execute("SELECT formula, value, split FROM materials WHERE property = %s AND "
                           "(%s = '' OR strpos(formula, %s) > 0) ORDER BY length(formula), formula "
                           "LIMIT 50", (prop, search, search)).fetchall()
    return jsonify(total=total, rows=rows)


if __name__ == "__main__":
    try:
        with connect() as con:
            con.execute("SELECT 1 FROM model_scores LIMIT 1")
    except Exception as e:
        raise SystemExit(f"Database not ready. Run 'python backend/setup_db.py' first.\n{e}")
    app.run(host="127.0.0.1", port=5000)
