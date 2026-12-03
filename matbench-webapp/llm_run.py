"""Evaluate LLMs on the same test split as the classical models. Small models; a free Google Colab T4 GPU is recommended.

  python llm_run.py fewshot  --property band_gap            # 5-shot Qwen2.5-0.5B
  python llm_run.py fewshot  --property band_gap --shots 0  # 0-shot Qwen2.5-0.5B
  python llm_run.py finetune --property band_gap            # fine-tune T5-small encoder
"""
import argparse, json, re, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer, T5EncoderModel

from config import PROPERTIES
from train import split

ROOT = Path(__file__).parent
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
MODALITY_LABELS = {
    "composition": "chemical formula",
    "cif": "cif structure",
    "description": "structure description",
}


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


def metrics(y, pred, task="regression"):
    if task == "classification":
        prob = np.clip(pred, 0.0, 1.0)
        return {
            "roc_auc": float(roc_auc_score(y, prob)),
            "accuracy": float(accuracy_score(y, (prob >= 0.5).astype(int))),
        }
    mae = mean_absolute_error(y, pred)
    return {
        "mae": float(mae),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)),
        "mad_mae": float(np.mean(np.abs(y - y.mean())) / mae),
    }


def select_shots(y, train, task="regression", k=5):
    """Select diverse few-shot examples across target quantiles (or balanced classes)."""
    rng = np.random.default_rng(SEED)
    if task == "classification":
        c0 = train[y[train] == 0]
        c1 = train[y[train] == 1]
        n0 = min(len(c0), k // 2)
        n1 = min(len(c1), k - n0)
        picked = list(rng.choice(c0, n0, replace=False)) + list(rng.choice(c1, n1, replace=False))
        rng.shuffle(picked)
        return np.array(picked)

    ordered = train[np.argsort(y[train])]
    bins = np.array_split(ordered, k)
    return np.array([int(rng.choice(b)) for b in bins if len(b) > 0])


def _format_target(val, info):
    if info["task"] == "classification":
        return "1 (metal)" if int(round(val)) == 1 else "0 (non-metal)"
    shown = 10 ** val if info["log10"] else val
    return f"{shown:.3f} {info['unit']}".strip()


def build_prompt_text(prop, target_input, modality="composition", shots=5):
    """Build LLM4Mat-Bench Table 4 JSON prompt (0-shot or diverse 5-shot)."""
    info = PROPERTIES[prop]
    rep_label = MODALITY_LABELS.get(modality, "chemical formula")
    ex_val = "1" if info["task"] == "classification" else f"3.97 {info['unit']}".strip()
    sys_prompt = (
        "You are a material scientist.\n"
        f"Look at the {rep_label} of the given crystalline material and predict its property.\n"
        f'The output must be in a json format. For example: {{"{info["name"]}": "{ex_val}"}}.\n'
        "Answer as precise as possible and in as few words as possible."
    )

    parts = [sys_prompt]
    if shots > 0:
        formulas, y, train, _, _ = load_data(prop)
        examples = select_shots(y, train, task=info["task"], k=shots)
        for i in examples:
            parts.append(
                f"chemical formula: {formulas[i]}\n"
                f"property name: {info['name']}.\n"
                f'{{"{info["name"]}": "{_format_target(y[i], info)}"}}'
            )
    parts.append(f"{rep_label}: {target_input}\nproperty name: {info['name']}.")
    return "\n\n".join(parts)


def prompt_builder(prop, tok, modality="composition", shots=5):
    """Return a callable mapping an input string to a model-ready prompt."""
    def prompt(target_input):
        text = build_prompt_text(prop, target_input, modality=modality, shots=shots)
        if tok and tok.chat_template:
            return tok.apply_chat_template([{"role": "user", "content": text}],
                                           tokenize=False, add_generation_prompt=True)
        return text

    return prompt


def parse_reply(reply, task="regression", log10=False):
    """Extract numeric prediction from JSON or free-text reply; return None if invalid."""
    text = (reply or "").strip()
    if not text:
        return None

    candidate = text
    json_match = re.search(r"\{.*\}", text, re.S)
    if json_match:
        try:
            obj = json.loads(json_match.group())
            if isinstance(obj, dict) and obj:
                candidate = str(next(iter(obj.values())))
        except Exception:
            pass

    if task == "classification":
        low = candidate.lower()
        if "non-metal" in low or "nonmetal" in low or "insulator" in low or "semiconductor" in low or "false" in low:
            return 0.0
        if "metal" in low or "true" in low:
            return 1.0
        m = NUMBER.search(candidate)
        if m:
            v = float(m.group())
            return min(max(v, 0.0), 1.0)
        return None

    m = NUMBER.search(candidate)
    if not m:
        return None
    value = float(m.group())
    if log10:
        return float(np.log10(value)) if value > 0 else None
    return value


def fewshot(prop, model_name, limit, shots=5):
    formulas, y, train, _, test = load_data(prop)
    test = test[:limit] if limit else test
    info = PROPERTIES[prop]
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name).to(DEVICE).eval()
    model = model.half() if DEVICE == "cuda" else model.float()

    prompt = prompt_builder(prop, tok, modality="composition", shots=shots)

    start = start_meter()
    replies = []
    for i in range(0, len(test), 16):
        batch = tok([prompt(f) for f in formulas[test[i:i + 16]]], return_tensors="pt",
                    padding=True, add_special_tokens=not tok.chat_template).to(DEVICE)
        with torch.no_grad():
            out = model.generate(**batch, max_new_tokens=24, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        replies += tok.batch_decode(out[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"\r{len(replies)}/{len(test)}", end="", flush=True)
    seconds = time.perf_counter() - start
    print()

    # Replies without a valid number/class are scored as training mean / base rate and counted in invalid_pct.
    pred, invalid = [], 0
    fallback = float(y[train].mean())
    for reply in replies:
        value = parse_reply(reply, task=info["task"], log10=info["log10"])
        if value is None or not np.isfinite(value):
            invalid += 1
            value = fallback
        pred.append(value)

    return model, {
        "method": f"{shots}-shot prompting",
        "train_s": 0.0,
        "n_test": len(test),
        "infer_s_per_1000": seconds / len(test) * 1000,
        "invalid_pct": 100 * invalid / len(test),
        **metrics(y[test], np.array(pred), task=info["task"]),
    }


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
    task = PROPERTIES[prop]["task"]
    formulas, y, train, val, test = load_data(prop)
    if limit:
        train, val, test = train[:limit], val[:limit], test[:limit]
    mean = 0.0 if task == "classification" else float(y[train].mean())
    std = 1.0 if task == "classification" else float(y[train].std())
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
                logits = model(b.input_ids, b.attention_mask)
                vals = torch.sigmoid(logits) if task == "classification" else logits
                out.append(vals.cpu().numpy())
        arr = np.concatenate(out)
        return arr if task == "classification" else arr * std + mean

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
            logits = model(b.input_ids, b.attention_mask)
            if task == "classification":
                target = torch.tensor(y[idx], dtype=torch.float32, device=DEVICE)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            else:
                target = torch.tensor((y[idx] - mean) / std, dtype=torch.float32, device=DEVICE)
                loss = torch.nn.functional.l1_loss(logits, target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val_pred = predict(val)
        val_score = (1.0 - roc_auc_score(y[val], val_pred)) if task == "classification" else mean_absolute_error(y[val], val_pred)
        metric_name = "1 - ROC AUC" if task == "classification" else "validation MAE"
        print(f"epoch {epoch + 1}/{epochs}  {metric_name} {val_score:.3f}")
        if val_score < best:
            best = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_s = time.perf_counter() - start
    model.load_state_dict(best_state)
    if not limit:  # keep the trained model so the web app can use it
        save = ROOT / "llm_models" / f"{prop}_t5"
        model.encoder.save_pretrained(save)
        tok.save_pretrained(save)
        torch.save({"head": {k: v.cpu() for k, v in model.head.state_dict().items()},
                    "mean": float(mean), "std": float(std), "task": task}, save / "head.pt")

    t0 = time.perf_counter()
    pred = predict(test)
    seconds = time.perf_counter() - t0
    return model, {
        "method": f"fine-tuned, {epochs} epochs",
        "train_s": train_s,
        "n_test": len(test),
        "infer_s_per_1000": seconds / len(test) * 1000,
        "invalid_pct": 0.0,
        **metrics(y[test], pred, task=task),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fewshot", "finetune"])
    parser.add_argument("--property", choices=list(PROPERTIES), default="band_gap")
    parser.add_argument("--model")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--shots", type=int, choices=[0, 5], default=5)
    parser.add_argument("--limit", type=int, default=0, help="use fewer samples for a quick trial")
    a = parser.parse_args()
    name = a.model or ("Qwen/Qwen2.5-0.5B-Instruct" if a.mode == "fewshot" else "google-t5/t5-small")

    if a.mode == "fewshot":
        model, result = fewshot(a.property, name, a.limit, shots=a.shots)
    else:
        model, result = finetune(a.property, name, a.epochs, a.limit)

    params = sum(p.numel() for p in model.parameters())
    size = sum(p.numel() * p.element_size() for p in model.parameters())
    result.update({
        "model": name.split("/")[-1],
        "property": a.property,
        "hardware": hardware(),
        "params_m": params / 1e6,
        "size_mb": size / 1e6,
        "vram_mb": torch.cuda.max_memory_allocated() / 1e6 if DEVICE == "cuda" else None,
        "trial": bool(a.limit),
    })
    folder = ROOT / "llm_results"
    folder.mkdir(exist_ok=True)
    suffix = "0shot" if (a.mode == "fewshot" and a.shots == 0) else a.mode
    path = folder / f"{a.property}_{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("Saved", path)
