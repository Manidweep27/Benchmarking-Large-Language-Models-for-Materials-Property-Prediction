"""LLM-Prop style model for composition input.

Follows the authors' recipe (vertaix/LLM4Mat-Bench, code/llmprop_and_matbert):
T5 v1.1 small encoder, [CLS] pooling, linear head with dropout, z-normalised
targets, MAE loss, AdamW with a one-cycle schedule.
Differences: standard T5 tokenizer (theirs is not in the repository), fewer epochs,
and our own data split. So report it as "LLM-Prop (our version)".

  python llmprop_run.py --property band_gap          # train (GPU)
"""
import argparse, json, time
from functools import lru_cache

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error
from transformers import AutoTokenizer, T5EncoderModel

from config import PROPERTIES
from llm_run import DEVICE, ROOT, SEED, hardware, load_data, metrics, start_meter

BASE = "google/t5-v1_1-small"


def connect_embeddings(encoder):
    encoder.encoder.embed_tokens = encoder.shared  # see note in llm_predict.py
    return encoder


class LLMProp(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.5),
                                        torch.nn.Linear(encoder.config.d_model, 1))

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(h[:, 0, :]).squeeze(-1)  # [CLS] position


def predict_many(model, tok, formulas, mean, std):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(formulas), 64):
            b = tok(["[CLS] " + f for f in formulas[i:i + 64]], return_tensors="pt",
                    padding=True, truncation=True, max_length=64).to(DEVICE)
            out.append(model(b.input_ids, b.attention_mask).cpu().numpy())
    return np.concatenate(out) * std + mean


@lru_cache(maxsize=3)
def load(prop):
    folder = ROOT / "llm_models" / f"{prop}_llmprop"
    saved = torch.load(folder / "head.pt", map_location="cpu", weights_only=True)
    model = LLMProp(connect_embeddings(T5EncoderModel.from_pretrained(folder)))
    model.head.load_state_dict(saved["head"])
    return model.float().to(DEVICE).eval(), AutoTokenizer.from_pretrained(folder), saved


def predict(prop, formula):
    model, tok, saved = load(prop)
    return float(predict_many(model, tok, [formula], saved["mean"], saved["std"])[0])


def train_model(prop, base, epochs):
    torch.manual_seed(SEED)
    formulas, y, train, val, test = load_data(prop)
    mean, std = float(y[train].mean()), float(y[train].std(ddof=1))
    tok = AutoTokenizer.from_pretrained(base)
    tok.add_tokens(["[CLS]"])
    encoder = T5EncoderModel.from_pretrained(base)
    encoder.resize_token_embeddings(len(tok))
    model = LLMProp(connect_embeddings(encoder)).float().to(DEVICE)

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
            b = tok(["[CLS] " + f for f in formulas[idx]], return_tensors="pt",
                    padding=True, truncation=True, max_length=64).to(DEVICE)
            target = torch.tensor((y[idx] - mean) / std, dtype=torch.float32, device=DEVICE)
            loss = torch.nn.functional.l1_loss(model(b.input_ids, b.attention_mask), target)
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
        val_mae = mean_absolute_error(y[val], predict_many(model, tok, list(formulas[val]), mean, std))
        print(f"epoch {epoch + 1}/{epochs}  validation MAE {val_mae:.3f}", flush=True)
        if val_mae < best:
            best = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_s = time.perf_counter() - start
    model.load_state_dict(best_state)

    t0 = time.perf_counter()
    pred = predict_many(model, tok, list(formulas[test]), mean, std)
    seconds = time.perf_counter() - t0

    folder = ROOT / "llm_models" / f"{prop}_llmprop"
    model.encoder.save_pretrained(folder)
    tok.save_pretrained(folder)
    torch.save({"head": {k: v.cpu() for k, v in model.head.state_dict().items()},
                "mean": mean, "std": std}, folder / "head.pt")

    params = sum(p.numel() for p in model.parameters())
    result = {"model": "LLM-Prop (our version)", "method": f"fine-tuned, {epochs} epochs",
              "property": prop, "train_s": train_s, "n_test": len(test),
              "infer_s_per_1000": seconds / len(test) * 1000, "invalid_pct": 0.0,
              **metrics(y[test], pred), "hardware": hardware(), "params_m": params / 1e6,
              "size_mb": params * 4 / 1e6,
              "vram_mb": torch.cuda.max_memory_allocated() / 1e6 if DEVICE == "cuda" else None,
              "trial": False}
    (ROOT / "llm_results").mkdir(exist_ok=True)
    (ROOT / "llm_results" / f"{prop}_llmprop.json").write_text(json.dumps(result, indent=2))

    # Reload from disk and confirm the saved model gives the same score.
    load.cache_clear()
    m2, t2, s2 = load(prop)
    again = mean_absolute_error(y[test], predict_many(m2, t2, list(formulas[test]), s2["mean"], s2["std"]))
    print(json.dumps(result, indent=2))
    print(f"MAE recorded: {result['mae']:.3f}   MAE after reloading: {again:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--property", choices=list(PROPERTIES), default="band_gap")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--model", default=BASE)
    a = parser.parse_args()
    train_model(a.property, a.model, a.epochs)
