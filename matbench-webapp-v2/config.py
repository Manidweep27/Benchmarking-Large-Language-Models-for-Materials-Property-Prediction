PROPERTIES = {
    "band_gap": {"name": "Band gap", "unit": "eV", "log10": False},
    "formation_energy": {"name": "Formation energy", "unit": "eV/atom", "log10": False},
    "bulk_modulus": {"name": "Bulk modulus", "unit": "GPa", "log10": True},
}
MODELS = {"rf": "Random Forest", "xgb": "XGBoost", "svr": "SVR"}

BENCHMARK_MODELS = {
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "svr": "SVR",
    "crabnet": "CrabNet (Attention)",
    "textprop": "LLM-Prop (Compact Text)",
}

MODEL_META = {
    "rf": {"family": "Classical ML", "input": "Composition (Magpie)"},
    "xgb": {"family": "Classical ML", "input": "Composition (Magpie)"},
    "svr": {"family": "Classical ML", "input": "Composition (Magpie)"},
    "crabnet": {"family": "GNN / Attention (CrabNet)", "input": "Composition (Element Attention)"},
    "textprop": {"family": "Task-Specific LM (LLM-Prop)", "input": "Formula + Crystal Text"},
}

# Values reported in LLM4Mat-Bench (arXiv 2411.00177v3), Materials Project,
# composition input, MAD:MAE. Different data splits from ours: reference only.
PAPER = {
    "band_gap": {"MatBERT-109M": 2.971, "LLM-Prop-35M": 2.345,
                 "Llama 2-7b-chat (5-shot)": 1.217, "Gemma 2-9b-it (5-shot)": 0.999},
    "formation_energy": {"MatBERT-109M": 8.151, "LLM-Prop-35M": 7.482,
                         "Llama 2-7b-chat (5-shot)": 0.330, "Gemma 2-9b-it (5-shot)": 0.519},
}
