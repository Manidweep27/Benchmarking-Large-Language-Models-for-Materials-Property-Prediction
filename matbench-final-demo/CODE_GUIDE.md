# Code guide (for the implementation video)

## How it works
    React (port 5173)  ->  Flask API (port 5000)  ->  ML models and LLMs
                                   |
                              PostgreSQL

## What each file does

| File | What to say |
|---|---|
| features.py | Reads a formula and turns it into numbers from element properties |
| train.py | 80/10/10 split; trains Random Forest, XGBoost, SVR; measures time, RAM, size |
| llm_run.py | Tests Qwen with 5 examples and fine-tunes T5-small |
| llmprop_run.py | Our version of the LLM-Prop method |
| llm_predict.py | Runs Qwen and T5 for one formula |
| backend/server.py | REST API: predict, scores, history, materials, CIF |
| backend/predictor.py | Calls each model and collects the answers |
| backend/cif.py | Reads a CIF file with pymatgen |
| backend/schema.sql | Database tables |
| backend/db.py | PostgreSQL connection |
| backend/setup_db.py | Creates the database and loads data and scores |
| frontend/src/App.jsx | Page navigation |
| frontend/src/api.js | Calls from React to Flask |
| frontend/src/pages/ | Predict, Compare, History, Dataset screens |

## One request, step by step
1. Predict.jsx sends the formula to POST /api/predict (api.js).
2. server.py checks the formula.
3. predictor.py runs the models.
4. server.py saves the prediction in PostgreSQL and returns the results.
5. Predict.jsx shows the table.

## Suggested video order (3 to 5 minutes)
1. Problem: accuracy versus computing cost.
2. Demo: Predict (MgO, formation energy), then GaAs band gap with LLMs.
3. Demo: upload backend/sample_GaAs.cif.
4. Demo: Compare models, History, Dataset.
5. Code: features.py, train.py, server.py, schema.sql, Predict.jsx.
6. Say what is planned next.

Do NOT show backend/.env on screen. It holds your database password.

## Implemented in this prototype
Composition input; CIF upload (formula only); Random Forest, XGBoost, SVR;
Qwen 5-shot, fine-tuned T5-small, LLM-Prop style model (band gap);
MAE, RMSE, R2, MAD:MAE, time, memory, size; React, Flask, PostgreSQL.

## Planned (say "planned", not "done")
LLM4Mat-Bench's own data; CIF structure and text description as model inputs;
MatBERT, CGCNN, Llama, Gemma, Mistral; zero-shot; classification (AUC);
more properties; online hosting.

## Data
Matbench Materials Project files from the CrabNet repository.
This is not the LLM4Mat-Bench dataset.
