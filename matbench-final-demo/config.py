PROPERTIES = {
    "band_gap": {
        "name": "Band gap",
        "unit": "eV",
        "log10": False,
        "task": "regression",
    },
    "formation_energy": {
        "name": "Formation energy",
        "unit": "eV/atom",
        "log10": False,
        "task": "regression",
    },
    "bulk_modulus": {
        "name": "Bulk modulus",
        "unit": "GPa",
        "log10": True,
        "task": "regression",
    },
    "shear_modulus": {
        "name": "Shear modulus",
        "unit": "GPa",
        "log10": True,
        "task": "regression",
    },
    "energy_above_hull": {
        "name": "Stability (E_hull)",
        "unit": "eV/atom",
        "log10": False,
        "task": "regression",
    },
    "is_metal": {
        "name": "Metal vs. Non-metal",
        "unit": "P(metal)",
        "log10": False,
        "task": "classification",
    },
}

# Models trained by train.py
MODELS = {
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "svr": "SVR",
    "catboost": "CatBoost",
}

# Models displayed in the benchmark comparison
BENCHMARK_MODELS = {
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "svr": "SVR",
    "catboost": "CatBoost",
    "crabnet": "CrabNet (Attention)",
    "textprop": "LLM-Prop (Compact Text)",
}

# Information displayed for each model
MODEL_META = {
    "rf": {
        "family": "Classical ML",
        "input": "Composition (Magpie)",
    },
    "xgb": {
        "family": "Classical ML",
        "input": "Composition (Magpie)",
    },
    "svr": {
        "family": "Classical ML",
        "input": "Composition (Magpie)",
    },
    "catboost": {
        "family": "Classical ML (Gradient Boosting)",
        "input": "Composition (Magpie)",
    },
    "crabnet": {
        "family": "GNN / Attention (CrabNet)",
        "input": "Composition (Element Attention)",
    },
    "textprop": {
        "family": "Task-Specific LM (LLM-Prop)",
        "input": "Formula + Crystal Text",
    },
}


def model_label(prop: str, key: str) -> str:
    """Return the correct model name for the selected property."""
    if key == "svr" and PROPERTIES[prop]["task"] == "classification":
        return "SVC"
    return BENCHMARK_MODELS.get(key, MODELS.get(key, key))


# Values reported in LLM4Mat-Bench (Mach. Learn.: Sci. Technol. 6 (2025) 020501 / arXiv:2411.00177v3).
# Tables D1/D11 (Materials Project), D2/D12 (JARVIS-DFT Kv). Different splits from ours: reference only.
PAPER_BENCHMARKS = {
    "band_gap": [
        {"modality": "Comp.", "model": "MatBERT-109M", "mad_mae": 2.971, "mae": 0.401, "note": "MP"},
        {"modality": "Comp.", "model": "LLM-Prop-35M", "mad_mae": 2.345, "mae": 0.508, "note": "MP"},
        {"modality": "Comp.", "model": "Llama 2-7b-chat (5-shot)", "mad_mae": 1.217, "mae": 0.979, "note": "MP"},
        {"modality": "Comp.", "model": "Gemma 2-9b-it (5-shot)", "mad_mae": 0.999, "mae": 1.192, "note": "MP"},
        {"modality": "Comp.", "model": "Mistral 7b-Instruct (5-shot)", "mad_mae": 0.898, "mae": 1.326, "note": "MP"},
        {"modality": "Comp.", "model": "Llama 2-7b-chat (0-shot)", "mad_mae": 0.623, "mae": 1.913, "note": "MP"},
        {"modality": "CIF", "model": "LLM-Prop-35M", "mad_mae": 3.758, "mae": 0.317, "note": "MP"},
        {"modality": "CIF", "model": "MatBERT-109M", "mad_mae": 3.423, "mae": 0.348, "note": "MP"},
        {"modality": "CIF", "model": "CGCNN (baseline)", "mad_mae": 3.255, "mae": 0.366, "note": "MP"},
        {"modality": "CIF", "model": "Gemma 2-9b-it (5-shot)", "mad_mae": 1.181, "mae": 1.009, "note": "MP"},
        {"modality": "CIF", "model": "Llama 2-7b-chat (5-shot)", "mad_mae": 1.111, "mae": 1.072, "note": "MP"},
        {"modality": "Descr.", "model": "LLM-Prop-35M", "mad_mae": 3.931, "mae": 0.303, "note": "MP"},
        {"modality": "Descr.", "model": "MatBERT-109M", "mad_mae": 3.524, "mae": 0.338, "note": "MP"},
        {"modality": "Descr.", "model": "Llama 2-7b-chat (5-shot)", "mad_mae": 1.061, "mae": 1.123, "note": "MP"},
        {"modality": "Descr.", "model": "Mistral 7b-Instruct (5-shot)", "mad_mae": 0.951, "mae": 1.252, "note": "MP"},
        {"modality": "Descr.", "model": "Gemma 2-9b-it (5-shot)", "mad_mae": 0.946, "mae": 1.259, "note": "MP"},
    ],
    "formation_energy": [
        {"modality": "Comp.", "model": "MatBERT-109M", "mad_mae": 8.151, "mae": 0.123, "note": "MP FEPA"},
        {"modality": "Comp.", "model": "LLM-Prop-35M", "mad_mae": 7.482, "mae": 0.134, "note": "MP FEPA"},
        {"modality": "Comp.", "model": "Gemma 2-9b-it (5-shot)", "mad_mae": 0.519, "mae": 1.932, "note": "MP FEPA"},
        {"modality": "Comp.", "model": "Llama 2-7b-chat (5-shot)", "mad_mae": 0.330, "mae": 3.034, "note": "MP FEPA"},
        {"modality": "CIF", "model": "LLM-Prop-35M", "mad_mae": 14.322, "mae": 0.070, "note": "MP FEPA"},
        {"modality": "CIF", "model": "MatBERT-109M", "mad_mae": 11.017, "mae": 0.091, "note": "MP FEPA"},
        {"modality": "CIF", "model": "CGCNN (baseline)", "mad_mae": 8.151, "mae": 0.123, "note": "MP FEPA"},
        {"modality": "CIF", "model": "Gemma 2-9b-it (5-shot)", "mad_mae": 0.696, "mae": 1.440, "note": "MP FEPA"},
        {"modality": "Descr.", "model": "LLM-Prop-35M", "mad_mae": 15.913, "mae": 0.063, "note": "MP FEPA"},
        {"modality": "Descr.", "model": "MatBERT-109M", "mad_mae": 11.935, "mae": 0.084, "note": "MP FEPA"},
        {"modality": "Descr.", "model": "Llama 2-7b-chat (5-shot)", "mad_mae": 0.394, "mae": 2.544, "note": "MP FEPA"},
    ],
    "bulk_modulus": [
        {"modality": "Comp.", "model": "MatBERT-109M", "mad_mae": 2.906, "mae": 18.498, "note": "JARVIS-DFT Kv"},
        {"modality": "Comp.", "model": "LLM-Prop-35M", "mad_mae": 2.162, "mae": 24.868, "note": "JARVIS-DFT Kv"},
        {"modality": "Comp.", "model": "Gemma 2-9b-it (5-shot)", "mad_mae": 1.257, "mae": 42.779, "note": "JARVIS-DFT Kv"},
        {"modality": "Comp.", "model": "Llama 2-7b-chat (5-shot)", "mad_mae": 0.880, "mae": 61.121, "note": "JARVIS-DFT Kv"},
        {"modality": "CIF", "model": "MatBERT-109M", "mad_mae": 4.283, "mae": 12.553, "note": "JARVIS-DFT Kv"},
        {"modality": "CIF", "model": "LLM-Prop-35M", "mad_mae": 4.121, "mae": 13.046, "note": "JARVIS-DFT Kv"},
        {"modality": "CIF", "model": "CGCNN (baseline)", "mad_mae": 3.715, "mae": 14.470, "note": "JARVIS-DFT Kv"},
        {"modality": "Descr.", "model": "MatBERT-109M", "mad_mae": 4.252, "mae": 12.645, "note": "JARVIS-DFT Kv"},
        {"modality": "Descr.", "model": "LLM-Prop-35M", "mad_mae": 4.128, "mae": 13.023, "note": "JARVIS-DFT Kv"},
        {"modality": "Descr.", "model": "Llama 2-7b-chat (5-shot)", "mad_mae": 0.870, "mae": 61.783, "note": "JARVIS-DFT Kv"},
    ],
    "is_metal": [
        {"modality": "CIF", "model": "CGCNN (baseline)", "roc_auc": 0.882, "note": "MP Is Stable (reference binary task)"},
        {"modality": "Descr.", "model": "MatBERT-109M", "roc_auc": 0.794, "note": "MP Is Stable (reference binary task)"},
        {"modality": "Descr.", "model": "LLM-Prop-35M", "roc_auc": 0.794, "note": "MP Is Stable (reference binary task)"},
        {"modality": "Comp.", "model": "MatBERT-109M", "roc_auc": 0.764, "note": "MP Is Stable (reference binary task)"},
        {"modality": "Comp.", "model": "LLM-Prop-35M", "roc_auc": 0.746, "note": "MP Is Stable (reference binary task)"},
        {"modality": "Comp.", "model": "Gemma 2-9b-it (5-shot)", "roc_auc": 0.512, "note": "MP Is Stable (reference binary task)"},
        {"modality": "Comp.", "model": "Llama 2-7b-chat (5-shot)", "roc_auc": 0.502, "note": "MP Is Stable (reference binary task)"},
    ],
}

PAPER = {
    prop: {row["model"]: row["mad_mae"] for row in rows if row["modality"] == "Comp." and "mad_mae" in row}
    for prop, rows in PAPER_BENCHMARKS.items()
}
