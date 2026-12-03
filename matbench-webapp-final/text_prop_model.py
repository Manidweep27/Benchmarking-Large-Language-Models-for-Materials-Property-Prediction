"""Compact PyTorch Sequence Transformer for LLM4Mat text/description & formula inputs.

Mirrors the LLM-Prop architecture in llmprop_run.py and Welcome_To_Colab.ipynb:
[CLS] + tokenized material text -> TransformerEncoder -> [CLS] pooling -> Dropout + Linear head,
trained with z-normalized targets and MAE loss on the shared 80/10/10 split.
"""
from __future__ import annotations

import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

from config import PROPERTIES
from features import ELEMENTS, parse_formula
from train import split

ROOT = Path(__file__).parent
SEED = 42
MAX_LEN = 96

# Build deterministic vocabulary covering special tokens, all elements, digits,
# punctuation, and common crystal-text / stoichiometry words.
_SPECIAL = ["[PAD]", "[UNK]", "[CLS]"]
_ELEMENTS = list(ELEMENTS.index)
_DIGITS = list("0123456789.")
_KEYWORDS = [
    "formula", "elements", "fraction", "count", "crystal", "structure", "system",
    "cubic", "tetragonal", "orthorhombic", "hexagonal", "trigonal", "monoclinic", "triclinic",
    "crystalline", "space", "group", "sites", "unit", "cell", "lattice", "parameters",
    "volume", "density", "atomic", "oxide", "nitride", "carbide", "sulfide", "halide",
    "phosphate", "perovskite", "spinel", "layered", "ionic", "covalent", "metallic",
    "octahedrally", "tetrahedrally", "coordinated", "metal", "transition", "binary", "ternary",
    "quaternary", "single", "element", "high", "low", "symmetry", "deg", "g/cm3",
]
_CHARS = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ()[]|-:,/;=")

VOCAB: list[str] = []
for tok in _SPECIAL + _ELEMENTS + _KEYWORDS + _DIGITS + _CHARS:
    if tok not in VOCAB:
        VOCAB.append(tok)
TOKEN_TO_ID = {t: i for i, t in enumerate(VOCAB)}
CLS_ID = TOKEN_TO_ID["[CLS]"]
UNK_ID = TOKEN_TO_ID["[UNK]"]

_TOKEN_RE = re.compile(r"[A-Z][a-z]?|[a-z]+|[0-9]|\.|[^\s]")


def format_material_prompt(formula: str, description: str = "") -> str:
    """Create a canonical LLM-Prop style text representation from formula + optional crystal text."""
    comp = parse_formula(formula)
    total = sum(comp.values()) or 1.0
    parts = [f"{el} {n / total:.3f}" for el, n in sorted(comp.items(), key=lambda kv: -kv[1])]
    kind = {1: "single element", 2: "binary", 3: "ternary", 4: "quaternary"}.get(len(comp), "multinary")
    base = f"formula {formula} | {kind} | elements " + " ".join(parts)
    if description and description.strip():
        return f"{base} | crystal {description.strip()}"
    return base


def tokenize_texts(texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize text prompts into (input_ids, attention_mask) tensors."""
    n = len(texts)
    ids = np.zeros((n, MAX_LEN), dtype=np.int64)
    mask = np.zeros((n, MAX_LEN), dtype=np.bool_)

    for i, text in enumerate(texts):
        seq = [CLS_ID]
        for raw_tok in _TOKEN_RE.findall(text):
            if raw_tok in TOKEN_TO_ID:
                seq.append(TOKEN_TO_ID[raw_tok])
            elif raw_tok.lower() in TOKEN_TO_ID:
                seq.append(TOKEN_TO_ID[raw_tok.lower()])
            else:
                for ch in raw_tok:
                    seq.append(TOKEN_TO_ID.get(ch, UNK_ID))
            if len(seq) >= MAX_LEN:
                break
        seq = seq[:MAX_LEN]
        ids[i, :len(seq)] = seq
        mask[i, :len(seq)] = True

    max_used = max(1, int(mask.sum(axis=1).max()))
    return torch.from_numpy(ids[:, :max_used]), torch.from_numpy(mask[:, :max_used])


class TextPropRegressor(nn.Module):
    """LLM-Prop style Transformer encoder with [CLS] pooling and linear regression head."""

    def __init__(self, vocab_size: int = len(VOCAB), d_model: int = 48,
                 nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(MAX_LEN, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        h = self.encoder(x, src_key_padding_mask=~attention_mask)
        return self.head(h[:, 0, :]).squeeze(-1)


def _predict_batches(model: TextPropRegressor, ids: torch.Tensor, mask: torch.Tensor,
                     mean: float, std: float, task: str = "regression", batch_size: int = 512) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ids), batch_size):
            logits = model(ids[i:i + batch_size], mask[i:i + batch_size])
            vals = torch.sigmoid(logits) if task == "classification" else logits
            out.append(vals.cpu().numpy())
    arr = np.concatenate(out)
    return arr if task == "classification" else arr * std + mean


def train_property(prop: str, epochs: int = 10, batch_size: int = 256, lr: float = 4e-3) -> dict:
    """Train TextPropRegressor on the 80/10/10 split and return benchmark metrics."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    task = PROPERTIES[prop]["task"]
    df = pd.read_csv(ROOT / "data" / f"{prop}.csv")
    formulas = df.formula.to_numpy()
    y = df.target.to_numpy(dtype=np.float32)
    train_idx, val_idx, test_idx = split(len(y))

    proc = psutil.Process()
    start_rss = proc.memory_info().rss

    t_start = time.perf_counter()
    prompts = [format_material_prompt(str(f)) for f in formulas]
    ids, mask = tokenize_texts(prompts)
    mean = 0.0 if task == "classification" else float(y[train_idx].mean())
    std = 1.0 if task == "classification" else (float(y[train_idx].std()) or 1.0)

    model = TextPropRegressor()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, int(np.ceil(len(train_idx) / batch_size)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps)
    rng = np.random.default_rng(SEED)

    best_val = float("inf")
    best_state = None
    peak_rss = proc.memory_info().rss

    for _ in range(epochs):
        model.train()
        order = rng.permutation(train_idx)
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            pred = model(ids[idx], mask[idx])
            if task == "classification":
                target = torch.from_numpy(y[idx])
                loss = nn.functional.binary_cross_entropy_with_logits(pred, target)
            else:
                target = torch.from_numpy((y[idx] - mean) / std)
                loss = nn.functional.l1_loss(pred, target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        peak_rss = max(peak_rss, proc.memory_info().rss)
        val_pred = _predict_batches(model, ids[val_idx], mask[val_idx], mean, std, task=task)
        val_score = (1.0 - float(roc_auc_score(y[val_idx], val_pred))) if task == "classification" else float(mean_absolute_error(y[val_idx], val_pred))
        if val_score < best_val:
            best_val = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t_start
    ram_mb = max(0.0, (peak_rss - start_rss) / 1e6)
    model.load_state_dict(best_state)

    t_inf = time.perf_counter()
    test_pred = _predict_batches(model, ids[test_idx], mask[test_idx], mean, std, task=task)
    infer_s = time.perf_counter() - t_inf

    (ROOT / "models").mkdir(exist_ok=True)
    save_path = ROOT / "models" / f"{prop}_textprop.pt"
    torch.save({"state_dict": best_state, "mean": mean, "std": std, "task": task}, save_path)

    params = sum(p.numel() for p in model.parameters())
    out = {
        "train_s": float(train_s),
        "infer_s_per_1000": float(infer_s / len(test_idx) * 1000),
        "ram_mb": float(ram_mb),
        "size_mb": float(os.path.getsize(save_path) / 1e6),
        "params_m": float(params / 1e6),
        "invalid_pct": 0.0,
    }
    if task == "classification":
        out["roc_auc"] = float(roc_auc_score(y[test_idx], test_pred))
        out["accuracy"] = float(accuracy_score(y[test_idx], (test_pred >= 0.5).astype(int)))
    else:
        mae = float(mean_absolute_error(y[test_idx], test_pred))
        mad = float(np.mean(np.abs(y[test_idx] - y[test_idx].mean())))
        out.update({
            "mae": mae,
            "rmse": float(np.sqrt(mean_squared_error(y[test_idx], test_pred))),
            "r2": float(r2_score(y[test_idx], test_pred)),
            "mad_mae": float(mad / mae),
        })
    return out


@lru_cache(maxsize=4)
def load_textprop(prop: str) -> tuple[TextPropRegressor, float, float, str]:
    ckpt = torch.load(ROOT / "models" / f"{prop}_textprop.pt", map_location="cpu", weights_only=True)
    model = TextPropRegressor()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    task = ckpt.get("task", PROPERTIES[prop]["task"])
    return model, float(ckpt["mean"]), float(ckpt["std"]), task


def predict_textprop(prop: str, formula: str, description: str = "") -> float:
    model, mean, std, task = load_textprop(prop)
    prompt = format_material_prompt(formula, description)
    ids, mask = tokenize_texts([prompt])
    return float(_predict_batches(model, ids, mask, mean, std, task=task)[0])


def train_all_and_update_results() -> None:
    results_path = ROOT / "models" / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {"machine": "CPU", "properties": {}}
    for prop in PROPERTIES:
        metrics = train_property(prop)
        results["properties"][prop]["models"]["textprop"] = metrics
        if PROPERTIES[prop]["task"] == "classification":
            print(f"{prop:18s}TextProp        AUC={metrics['roc_auc']:.3f} Acc={metrics['accuracy']:.3f} "
                  f"time={metrics['train_s']:.1f}s size={metrics['size_mb']:.2f}MB", flush=True)
        else:
            print(f"{prop:18s}TextProp        MAE={metrics['mae']:.3f} R2={metrics['r2']:.3f} "
                  f"MAD:MAE={metrics['mad_mae']:.2f} time={metrics['train_s']:.1f}s size={metrics['size_mb']:.2f}MB", flush=True)
    results_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    train_all_and_update_results()
