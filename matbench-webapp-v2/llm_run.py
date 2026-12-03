"""Evaluate LLMs on the same test split as the classical models. Small models; a free Google Colab T4 GPU is recommended.

  python llm_run.py fewshot  --property band_gap   # small chat LLM, 5 examples, no training
  python llm_run.py finetune --property band_gap   # fine-tune T5-small encoder (LLM-Prop style)
"""
import argparse, json, re, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from transformers import AutoModelForCausalLM, AutoTokenizer, T5EncoderModel

from config import PROPERTIES
from train import split

ROOT = Path(__file__).parent
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def load_data(prop):
    df = pd.read_csv(ROOT / "data" / f"{prop}.csv")
    train, val, test = split(len(df))
    return df.formula.to_numpy(), df.target.to_numpy(), train, val, test


def hardware():
    return torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"


def start_meter():
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def metrics(y, pred):
    mae = mean_absolute_error(y, pred)
    return {"mae": float(mae), "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred)),
            "mad_mae": float(np.mean(np.abs(y - y.mean())) / mae)}


def prompt_builder(prop, tok):
    """The same 5-shot prompt is used for evaluation and for the web app."""
    formulas, y, train, _, _ = load_data(prop)
    info = PROPERTIES[prop]
    shown = lambda v: 10 ** v if info["log10"] else v
    examples = np.random.default_rng(SEED).choice(train, 5, replace=False)
    shots = "\n".join(f"Formula: {formulas[i]}\n{info['name']} ({info['unit']}): {shown(y[i]):.3f}"
                      for i in examples)

    def prompt(formula):
        text = (f"Predict the {info['name'].lower()} of a crystalline material. "
                f"Reply with one number only.\n{shots}\nFormula: {formula}\n"
                f"{info['name']} ({info['unit']}):")
        if tok.chat_template:
            return tok.apply_chat_template([{"role": "user", "content": text}],
                                           tokenize=False, add_generation_prompt=True)
        return text

    return prompt


def fewshot(prop, model_name, limit):
    formulas, y, train, _, test = load_data(prop)
    test = test[:limit] if limit else test
    info = PROPERTIES[prop]
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name).to(DEVICE).eval()
    model = model.half() if DEVICE == "cuda" else model.float()

    prompt = prompt_builder(prop, tok)

    start = start_meter()
    replies = []
    for i in range(0, len(test), 16):
        batch = tok([prompt(f) for f in formulas[test[i:i + 16]]], return_tensors="pt",
                    padding=True, add_special_tokens=not tok.chat_template).to(DEVICE)
        with torch.no_grad():
            out = model.generate(**batch, max_new_tokens=12, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        replies += tok.batch_decode(out[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"\r{len(replies)}/{len(test)}", end="", flush=True)
    seconds = time.perf_counter() - start
    print()

    # A reply with no usable number is "invalid" and is scored as the training mean.
    pred, invalid = [], 0
    for reply in replies:
        m = NUMBER.search(reply)
        value = float(m.group()) if m else None
        if value is not None and info["log10"]:
            value = np.log10(value) if value > 0 else None
        if value is None or not np.isfinite(value):
            invalid += 1
            value = y[train].mean()
        pred.append(value)

    return model, {"method": "5-shot prompting", "train_s": 0.0, "n_test": len(test),
                   "infer_s_per_1000": seconds / len(test) * 1000,
                   "invalid_pct": 100 * invalid / len(test), **metrics(y[test], np.array(pred))}


class Regressor(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.encoder = T5EncoderModel.from_pretrained(name)
        self.head = torch.nn.Linear(self.encoder.config.d_model, 1)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        return self.head((h * mask).sum(1) / mask.sum(1)).squeeze(-1)


def finetune(prop, model_name, epochs, limit):
    torch.manual_seed(SEED)
    formulas, y, train, val, test = load_data(prop)
    if limit:
        train, val, test = train[:limit], val[:limit], test[:limit]
    mean, std = y[train].mean(), y[train].std()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = Regressor(model_name).float().to(DEVICE)
    encode = lambda idx: tok(list(formulas[idx]), return_tensors="pt", padding=True,
                             truncation=True, max_length=64).to(DEVICE)

    def predict(idx):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), 64):
                b = encode(idx[i:i + 64])
                out.append(model(b.input_ids, b.attention_mask).cpu().numpy())
        return np.concatenate(out) * std + mean

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    rng = np.random.default_rng(SEED)
    best, best_state = float("inf"), None
    start = start_meter()
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(train)
        for i in range(0, len(order), 32):
            idx = order[i:i + 32]
            b = encode(idx)
            target = torch.tensor((y[idx] - mean) / std, dtype=torch.float32, device=DEVICE)
            loss = torch.nn.functional.l1_loss(model(b.input_ids, b.attention_mask), target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val_mae = mean_absolute_error(y[val], predict(val))
        print(f"epoch {epoch + 1}/{epochs}  validation MAE {val_mae:.3f}")
        if val_mae < best:
            best = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_s = time.perf_counter() - start
    model.load_state_dict(best_state)
    if not limit:  # keep the trained model so the web app can use it
        save = ROOT / "llm_models" / f"{prop}_t5"
        model.encoder.save_pretrained(save)
        tok.save_pretrained(save)
        torch.save({"head": {k: v.cpu() for k, v in model.head.state_dict().items()},
                    "mean": float(mean), "std": float(std)}, save / "head.pt")

    t0 = time.perf_counter()
    pred = predict(test)
    seconds = time.perf_counter() - t0
    return model, {"method": f"fine-tuned, {epochs} epochs", "train_s": train_s, "n_test": len(test),
                   "infer_s_per_1000": seconds / len(test) * 1000, "invalid_pct": 0.0,
                   **metrics(y[test], pred)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fewshot", "finetune"])
    parser.add_argument("--property", choices=list(PROPERTIES), default="band_gap")
    parser.add_argument("--model")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0, help="use fewer samples for a quick trial")
    a = parser.parse_args()
    name = a.model or ("Qwen/Qwen2.5-0.5B-Instruct" if a.mode == "fewshot" else "google-t5/t5-small")

    if a.mode == "fewshot":
        model, result = fewshot(a.property, name, a.limit)
    else:
        model, result = finetune(a.property, name, a.epochs, a.limit)

    params = sum(p.numel() for p in model.parameters())
    size = sum(p.numel() * p.element_size() for p in model.parameters())
    result.update({"model": name.split("/")[-1], "property": a.property, "hardware": hardware(),
                   "params_m": params / 1e6, "size_mb": size / 1e6,
                   "vram_mb": torch.cuda.max_memory_allocated() / 1e6 if DEVICE == "cuda" else None,
                   "trial": bool(a.limit)})
    folder = ROOT / "llm_results"
    folder.mkdir(exist_ok=True)
    path = folder / f"{a.property}_{a.mode}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("Saved", path)
