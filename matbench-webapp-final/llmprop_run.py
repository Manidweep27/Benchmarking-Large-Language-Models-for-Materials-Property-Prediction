"""LLM-Prop style model for composition (or text/CIF with optional xVal) input.

Follows the authors' recipe (vertaix/LLM4Mat-Bench, code/llmprop_and_matbert):
T5 v1.1 small encoder, [CLS] pooling, linear head with dropout, z-normalised
targets (or BCE for classification), MAE loss, AdamW with a one-cycle schedule.
Optional --xval replaces numeric literals with [NUM] tokens scaled by their
float magnitude (Section 3.1.2, Golkar et al. 2023) for CIF/text inputs.

  python llmprop_run.py --property band_gap          # train (GPU)
  python llmprop_run.py --property band_gap --xval   # train with xVal numeric encoding
"""
import argparse, json, re, time
from functools import lru_cache

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, roc_auc_score
from transformers import AutoTokenizer, T5EncoderModel

from config import PROPERTIES
from llm_run import DEVICE, ROOT, SEED, hardware, load_data, metrics, start_meter

BASE = "google/t5-v1_1-small"
NUM_TOKEN = "[NUM]"
XVAL_NUM = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?")


def connect_embeddings(encoder):
    encoder.encoder.embed_tokens = encoder.shared  # see note in llm_predict.py
    return encoder


def apply_xval(text):
    """Replace standalone numeric values with [NUM] and return (masked_text, values)."""
    vals = []

    def _sub(match):
        vals.append(float(match.group()))
        return NUM_TOKEN

    return XVAL_NUM.sub(_sub, text), vals


def build_xval_scales(input_ids, num_lists, num_token_id, device):
    """Build per-token multiplier tensor (1.0 everywhere except [NUM] positions)."""
    scales = torch.ones_like(input_ids, dtype=torch.float32, device=device)
    for row_idx, (ids_row, vals) in enumerate(zip(input_ids, num_lists)):
        if not vals:
            continue
        positions = (ids_row == num_token_id).nonzero(as_tuple=False).flatten()
        for pos, val in zip(positions[:len(vals)], vals):
            scales[row_idx, pos] = float(val)
    return scales


class LLMProp(torch.nn.Module):
    def __init__(self, encoder, num_token_id=None):
        super().__init__()
        self.encoder = encoder
        self.num_token_id = num_token_id
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.5),
                                        torch.nn.Linear(encoder.config.d_model, 1))

    def forward(self, input_ids, attention_mask, num_lists=None):
        if self.num_token_id is not None and num_lists is not None:
            embeds = self.encoder.shared(input_ids)
            scales = build_xval_scales(input_ids, num_lists, self.num_token_id, input_ids.device)
            h = self.encoder(inputs_embeds=embeds * scales.unsqueeze(-1),
                             attention_mask=attention_mask).last_hidden_state
        else:
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(h[:, 0, :]).squeeze(-1)  # [CLS] position


def _encode_batch(tok, texts, use_xval, max_length=64):
    if use_xval:
        masked, num_lists = zip(*[apply_xval(t) for t in texts])
        b = tok(["[CLS] " + t for t in masked], return_tensors="pt",
                padding=True, truncation=True, max_length=max_length).to(DEVICE)
        return b, list(num_lists)
    b = tok(["[CLS] " + t for t in texts], return_tensors="pt",
            padding=True, truncation=True, max_length=max_length).to(DEVICE)
    return b, None


def predict_many(model, tok, formulas, mean, std, task="regression", use_xval=False, max_length=64):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(formulas), 64):
            b, num_lists = _encode_batch(tok, formulas[i:i + 64], use_xval, max_length=max_length)
            logits = model(b.input_ids, b.attention_mask, num_lists=num_lists)
            vals = torch.sigmoid(logits) if task == "classification" else logits
            out.append(vals.cpu().numpy())
    arr = np.concatenate(out)
    return arr if task == "classification" else arr * std + mean


@lru_cache(maxsize=4)
def load(prop):
    folder = ROOT / "llm_models" / f"{prop}_llmprop"
    saved = torch.load(folder / "head.pt", map_location="cpu", weights_only=True)
    tok = AutoTokenizer.from_pretrained(folder)
    num_id = tok.convert_tokens_to_ids(NUM_TOKEN) if saved.get("use_xval") else None
    model = LLMProp(connect_embeddings(T5EncoderModel.from_pretrained(folder)), num_token_id=num_id)
    model.head.load_state_dict(saved["head"])
    return model.float().to(DEVICE).eval(), tok, saved


def predict(prop, formula):
    model, tok, saved = load(prop)
    task = saved.get("task", PROPERTIES[prop]["task"])
    use_xval = bool(saved.get("use_xval", False))
    max_len = int(saved.get("max_length", 64))
    return float(predict_many(model, tok, [formula], saved["mean"], saved["std"],
                              task=task, use_xval=use_xval, max_length=max_len)[0])


def train_model(prop, base, epochs, use_xval=False, max_length=64):
    torch.manual_seed(SEED)
    task = PROPERTIES[prop]["task"]
    formulas, y, train, val, test = load_data(prop)
    mean = 0.0 if task == "classification" else float(y[train].mean())
    std = 1.0 if task == "classification" else float(y[train].std(ddof=1))

    tok = AutoTokenizer.from_pretrained(base)
    added = ["[CLS]", NUM_TOKEN] if use_xval else ["[CLS]"]
    tok.add_tokens(added)
    encoder = T5EncoderModel.from_pretrained(base)
    encoder.resize_token_embeddings(len(tok))
    num_id = tok.convert_tokens_to_ids(NUM_TOKEN) if use_xval else None
    model = LLMProp(connect_embeddings(encoder), num_token_id=num_id).float().to(DEVICE)

    steps = int(np.ceil(len(train) / 64))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.001, epochs=epochs,
                                                steps_per_epoch=steps, pct_start=0.3)
    best, best_state = float("inf"), None
    start = start_meter()
    for epoch in range(epochs):
        model.train()
        for i in range(0, len(train), 64):
            idx = train[i:i + 64]
            b, num_lists = _encode_batch(tok, list(formulas[idx]), use_xval, max_length=max_length)
            logits = model(b.input_ids, b.attention_mask, num_lists=num_lists)
            if task == "classification":
                target = torch.tensor(y[idx], dtype=torch.float32, device=DEVICE)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            else:
                target = torch.tensor((y[idx] - mean) / std, dtype=torch.float32, device=DEVICE)
                loss = torch.nn.functional.l1_loss(logits, target)
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()

        val_pred = predict_many(model, tok, list(formulas[val]), mean, std,
                                task=task, use_xval=use_xval, max_length=max_length)
        val_score = (1.0 - roc_auc_score(y[val], val_pred)) if task == "classification" else mean_absolute_error(y[val], val_pred)
        label = "1 - ROC AUC" if task == "classification" else "validation MAE"
        print(f"epoch {epoch + 1}/{epochs}  {label} {val_score:.3f}", flush=True)
        if val_score < best:
            best = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_s = time.perf_counter() - start
    model.load_state_dict(best_state)

    t0 = time.perf_counter()
    pred = predict_many(model, tok, list(formulas[test]), mean, std,
                        task=task, use_xval=use_xval, max_length=max_length)
    seconds = time.perf_counter() - t0

    folder = ROOT / "llm_models" / f"{prop}_llmprop"
    model.encoder.save_pretrained(folder)
    tok.save_pretrained(folder)
    torch.save({
        "head": {k: v.cpu() for k, v in model.head.state_dict().items()},
        "mean": mean,
        "std": std,
        "task": task,
        "use_xval": use_xval,
        "max_length": max_length,
    }, folder / "head.pt")

    params = sum(p.numel() for p in model.parameters())
    method = f"fine-tuned, {epochs} epochs" + (" + xVal" if use_xval else "")
    result = {
        "model": "LLM-Prop (our version)",
        "method": method,
        "property": prop,
        "train_s": train_s,
        "n_test": len(test),
        "infer_s_per_1000": seconds / len(test) * 1000,
        "invalid_pct": 0.0,
        **metrics(y[test], pred, task=task),
        "hardware": hardware(),
        "params_m": params / 1e6,
        "size_mb": params * 4 / 1e6,
        "vram_mb": torch.cuda.max_memory_allocated() / 1e6 if DEVICE == "cuda" else None,
        "trial": False,
    }
    (ROOT / "llm_results").mkdir(exist_ok=True)
    (ROOT / "llm_results" / f"{prop}_llmprop.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--property", choices=list(PROPERTIES), default="band_gap")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--model", default=BASE)
    parser.add_argument("--xval", action="store_true", help="enable xVal numeric token scaling")
    parser.add_argument("--max-length", type=int, default=64)
    a = parser.parse_args()
    train_model(a.property, a.model, a.epochs, use_xval=a.xval, max_length=a.max_length)
