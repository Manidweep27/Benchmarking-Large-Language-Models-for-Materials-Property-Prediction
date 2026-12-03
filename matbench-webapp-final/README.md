---
title: MatBench Multimodal Benchmark
emoji: 🧪
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# MatBench Multimodal Benchmark (Final Version)

Resource-efficient benchmarking web app for materials property prediction across **Composition formulas**, **CIF crystal structure files**, **Composition batch files (`.csv`, `.tsv`, `.txt`, `.json`)**, and **Crystal Text Descriptions**.

Compares **Classical ML baselines** (Random Forest, XGBoost, SVR/SVC), **CrabNet (Composition Self-Attention)**, and **LLM-Prop (Compact Text Transformer)**—plus optional HuggingFace LLMs—across:
- **Band gap** (`eV`, regression)
- **Formation energy** (`eV/atom`, regression)
- **Bulk modulus** (`GPa`, log10 regression)
- **Metal vs. Non-metal** (`is_metal`, `P(metal)`, binary classification)

## Run locally (Python 3.10+)

    pip install -r requirements.txt
    python train.py
    python crabnet_model.py
    python text_prop_model.py
    python app.py       # open http://127.0.0.1:5000

## Deploy for free on Hugging Face Spaces (Docker)

This folder includes a `Dockerfile`, `.dockerignore`, and Hugging Face Space YAML frontmatter (`sdk: docker`, `app_port: 7860`).

1. Create a free **Docker** Space at https://huggingface.co/new-space (CPU basic — 2 vCPU, 16 GB RAM, \$0).
2. Upload the contents of `matbench-webapp-final/` to the Space (or push via Git to `https://huggingface.co/spaces/<your-user>/<your-space>`).
3. Hugging Face Spaces will automatically build the `Dockerfile` and serve `app:app` via `gunicorn` on port `7860`.

## Files

| File | Purpose |
|---|---|
| `app.py` | Flask web interface & REST API (`/api/cif`, `/api/predict`) |
| `predictor_api.py` | Unified `MaterialsPropertyPredictor` multimodal gateway |
| `input_parsers.py` | CIF parser, crystal text generator, and composition file parser |
| `features.py` | Formula parsing, `canonical_formula`, and Magpie features |
| `train.py` | Trains Random Forest, XGBoost, and SVR/SVC (80/10/10 split) |
| `crabnet_model.py` | PyTorch CrabNet-style element attention regressor/classifier |
| `text_prop_model.py` | PyTorch compact LLM-Prop text transformer regressor/classifier |
| `samples/` | Sample `.cif`, `.csv`, and `.txt` files for testing |
| `data/` | Materials Project / CrabNet datasets (`band_gap`, `formation_energy`, `bulk_modulus`, `is_metal`) |
