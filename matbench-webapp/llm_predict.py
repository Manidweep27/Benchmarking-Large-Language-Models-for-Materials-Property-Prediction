"""Single-formula LLM predictions for the web app. Runs on CPU or GPU."""
from functools import lru_cache

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_run import DEVICE, NUMBER, ROOT, Regressor, prompt_builder

QWEN = "Qwen/Qwen2.5-0.5B-Instruct"


@lru_cache(maxsize=1)
def load_qwen(name=QWEN):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).to(DEVICE).eval()
    return tok, model.half() if DEVICE == "cuda" else model.float()


def qwen(prop, formula, name=QWEN):
    """Return the number in the model's reply, or None if there is none."""
    tok, model = load_qwen(name)
    text = prompt_builder(prop, tok)(formula)
    batch = tok([text], return_tensors="pt", add_special_tokens=not tok.chat_template).to(DEVICE)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    with torch.no_grad():
        out = model.generate(**batch, max_new_tokens=12, do_sample=False, pad_token_id=pad)
    reply = tok.decode(out[0, batch.input_ids.shape[1]:], skip_special_tokens=True)
    match = NUMBER.search(reply)
    return float(match.group()) if match else None


@lru_cache(maxsize=3)
def load_t5(prop):
    folder = ROOT / "llm_models" / f"{prop}_t5"
    saved = torch.load(folder / "head.pt", map_location="cpu", weights_only=True)
    model = Regressor(str(folder))
    # T5 stores one embedding table ("shared") and the encoder reuses it. Some versions of
    # transformers do not reconnect it on loading, so connect it here.
    model.encoder.encoder.embed_tokens = model.encoder.shared
    model.head.load_state_dict(saved["head"])
    return AutoTokenizer.from_pretrained(folder), model.float().to(DEVICE).eval(), saved


def t5(prop, formula):
    """Return the prediction in the dataset's units, or None if not trained yet."""
    if not (ROOT / "llm_models" / f"{prop}_t5" / "head.pt").exists():
        return None
    tok, model, saved = load_t5(prop)
    b = tok([formula], return_tensors="pt", truncation=True, max_length=64).to(DEVICE)
    with torch.no_grad():
        value = model(b.input_ids, b.attention_mask).item()
    return value * saved["std"] + saved["mean"]


if __name__ == "__main__":
    # Check that the loaded T5 model reproduces its recorded test score.
    import json

    import numpy as np

    from llm_run import load_data

    prop = "band_gap"
    formulas, y, _, _, test = load_data(prop)
    pred = np.array([t5(prop, f) for f in formulas[test]])
    recorded = json.loads((ROOT / "llm_results" / f"{prop}_finetune.json").read_text())
    print(f"MAE now:      {np.mean(np.abs(y[test] - pred)):.3f}")
    print(f"MAE recorded: {recorded['mae']:.3f}")
