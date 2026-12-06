"""Single-formula LLM predictions for the web app. Runs on CPU or GPU."""
from functools import lru_cache

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import PROPERTIES
from llm_run import DEVICE, ROOT, Regressor, parse_reply, prompt_builder

QWEN = "Qwen/Qwen2.5-0.5B-Instruct"


@lru_cache(maxsize=1)
def load_qwen(name=QWEN):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).to(DEVICE).eval()
    return tok, model.half() if DEVICE == "cuda" else model.float()


def qwen(prop, target_input, name=QWEN, modality="composition", shots=5, return_raw=False):
    """Return extracted number (and optional raw reply) from the chat LLM."""
    tok, model = load_qwen(name)
    info = PROPERTIES[prop]
    text = prompt_builder(prop, tok, modality=modality, shots=shots)(target_input)
    # Cap long CIF / description inputs to keep CPU/GPU latency reasonable
    batch = tok([text], return_tensors="pt", truncation=True, max_length=1536,
                add_special_tokens=not tok.chat_template).to(DEVICE)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    with torch.no_grad():
        out = model.generate(**batch, max_new_tokens=24, do_sample=False, pad_token_id=pad)
    reply = tok.decode(out[0, batch.input_ids.shape[1]:], skip_special_tokens=True).strip()
    value = parse_reply(reply, task=info["task"], log10=info["log10"])
    if return_raw:
        return value, reply
    return value


@lru_cache(maxsize=4)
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
    """Return the prediction in dataset units (or probability for classification), or None if untrained."""
    if not (ROOT / "llm_models" / f"{prop}_t5" / "head.pt").exists():
        return None
    tok, model, saved = load_t5(prop)
    b = tok([formula], return_tensors="pt", truncation=True, max_length=64).to(DEVICE)
    with torch.no_grad():
        raw = model(b.input_ids, b.attention_mask)
        if saved.get("task", PROPERTIES[prop]["task"]) == "classification":
            return float(torch.sigmoid(raw).item())
        value = raw.item()
    return value * saved["std"] + saved["mean"]


if __name__ == "__main__":
    # Check that the loaded T5 model reproduces its recorded test score.
    import json
    import numpy as np
    from llm_run import load_data

    prop = "band_gap"
    formulas, y, _, _, test = load_data(prop)
    raw_preds = [t5(prop, f) for f in formulas[test]]
    if any(v is None for v in raw_preds):
        raise SystemExit(f"Trained T5 model not found in llm_models/{prop}_t5. Run 'python llm_run.py finetune --property {prop}' first.")
    pred = np.array(raw_preds, dtype=float)
    recorded = json.loads((ROOT / "llm_results" / f"{prop}_finetune.json").read_text())
    print(f"MAE now:      {np.mean(np.abs(y[test] - pred)):.3f}")
    print(f"MAE recorded: {recorded['mae']:.3f}")
