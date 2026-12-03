"""Create the database and load materials and model scores into it.

Run once, and again whenever you train new models. Prediction history is kept.
"""
import json

import psycopg

from db import DB_NAME, HERE, connect
from predictor import ROOT, composition_key, real_units
from config import MODELS, PAPER, PROPERTIES
from train import load, split

NAMES = {"fewshot": "Qwen2.5-0.5B (5-shot)", "finetune": "T5-small (fine-tuned)",
         "llmprop": "LLM-Prop (our version)", "tinyllama": "TinyLlama-1.1B (5-shot)"}


def create_database():
    with connect("postgres", autocommit=True) as con:
        if not con.execute("SELECT 1 FROM pg_database WHERE datname = %s", (DB_NAME,)).fetchone():
            con.execute(psycopg.sql.SQL("CREATE DATABASE {}").format(psycopg.sql.Identifier(DB_NAME)))
            print("Created database", DB_NAME)


def load_materials(cur):
    cur.execute("DELETE FROM materials")
    for prop in PROPERTIES:
        _, y, formulas = load(prop)
        parts = dict(zip(("training", "validation", "test"), split(len(y))))
        rows = [(prop, str(formulas[i]), composition_key(formulas[i]),
                 float(real_units(prop, y[i])), name)
                for name, idx in parts.items() for i in idx]
        cur.executemany("INSERT INTO materials (property, formula, comp_key, value, split) "
                        "VALUES (%s, %s, %s, %s, %s)", rows)
        print(f"{prop}: {len(rows)} materials")


def add_score(cur, prop, key, name, kind, r, n_test):
    row = {**r, "property": prop, "model_key": key, "model_name": name, "kind": kind, "n_test": n_test}
    columns = ["property", "model_key", "model_name", "kind", "mae", "rmse", "r2", "mad_mae",
               "train_s", "infer_s_per_1000", "size_mb", "ram_mb", "vram_mb", "params_m",
               "n_test", "hardware"]
    cur.execute(f"INSERT INTO model_scores ({', '.join(columns)}) "
                f"VALUES ({', '.join(['%s'] * len(columns))})",
                [row.get(c) for c in columns])


def load_scores(cur):
    cur.execute("DELETE FROM model_scores")
    ml = json.loads((ROOT / "models" / "results.json").read_text())
    for prop, entry in ml["properties"].items():
        for key, r in entry["models"].items():
            add_score(cur, prop, key, MODELS[key], "ML",
                      {**r, "hardware": ml["machine"]}, entry["n_test"])
    for path in sorted((ROOT / "llm_results").glob("*.json")):
        r = json.loads(path.read_text())
        if r.get("trial"):
            print("Skipped trial result:", path.name)
            continue
        key = path.stem[len(r["property"]) + 1:]
        add_score(cur, r["property"], key, NAMES.get(key, r["model"]), "LLM", r, r["n_test"])
        print("Loaded LLM score:", path.name)

    cur.execute("DELETE FROM paper_scores")
    cur.executemany("INSERT INTO paper_scores VALUES (%s, %s, %s)",
                    [(p, m, v) for p, scores in PAPER.items() for m, v in scores.items()])


if __name__ == "__main__":
    try:
        create_database()
    except psycopg.OperationalError as e:
        raise SystemExit(f"Cannot connect to PostgreSQL. Check backend/.env\n{e}")
    with connect() as con, con.cursor() as cur:
        cur.execute((HERE / "schema.sql").read_text())
        load_materials(cur)
        load_scores(cur)
    print("Database ready. Now run: python backend/server.py")
