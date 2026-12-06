"""CrabNet-style Composition Self-Attention Regressor (PyTorch).

Implements the composition-based self-attention mechanism referenced in
Welcome_To_Colab.ipynb (Section 4: Integrating CrabNet for Composition-based
Property Prediction) using elemental Magpie features + fractional stoichiometry
embeddings + Transformer self-attention over elements in a formula.
"""
from __future__ import annotations

import json
import os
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
MAX_ELEMENTS = 12
ELEMENT_LIST = list(ELEMENTS.index)
ELEMENT_TO_IDX = {el: i + 1 for i, el in enumerate(ELEMENT_LIST)}  # 0 reserved for PAD
ELEM_MATRIX = ELEMENTS.to_numpy(dtype=np.float32)
ELEM_MEAN = ELEM_MATRIX.mean(axis=0)
ELEM_STD = np.where(ELEM_MATRIX.std(axis=0) > 1e-6, ELEM_MATRIX.std(axis=0), 1.0)
ELEM_NORM = np.vstack([
    np.zeros((1, ELEM_MATRIX.shape[1]), dtype=np.float32),
    (ELEM_MATRIX - ELEM_MEAN) / ELEM_STD,
])


def encode_compositions(formulas: list[str] | np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert formulas into (element_ids, element_features, fractions) tensors."""
    n = len(formulas)
    elem_ids = np.zeros((n, MAX_ELEMENTS), dtype=np.int64)
    fractions = np.zeros((n, MAX_ELEMENTS), dtype=np.float32)

    for row_i, formula in enumerate(formulas):
        comp = parse_formula(str(formula))
        items = sorted(comp.items(), key=lambda kv: -kv[1])[:MAX_ELEMENTS]
        total = sum(v for _, v in items) or 1.0
        for col_j, (el, amt) in enumerate(items):
            elem_ids[row_i, col_j] = ELEMENT_TO_IDX.get(el, 0)
            fractions[row_i, col_j] = amt / total

    elem_feats = ELEM_NORM[elem_ids]  # (n, MAX_ELEMENTS, 22)
    return (
        torch.from_numpy(elem_ids),
        torch.from_numpy(elem_feats),
        torch.from_numpy(fractions),
    )


class CrabNetRegressor(nn.Module):
    """Compositionally Restricted Attention Network for material property prediction."""

    def __init__(self, n_elements: int = len(ELEMENT_LIST) + 1, elem_dim: int = ELEM_MATRIX.shape[1],
                 d_model: int = 64, nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.elem_emb = nn.Embedding(n_elements, d_model // 2, padding_idx=0)
        self.prop_proj = nn.Linear(elem_dim, d_model // 2)
        self.frac_proj = nn.Sequential(
            nn.Linear(4, d_model),
            nn.SiLU(),
        )
        self.in_norm = nn.LayerNorm(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.attn_pool = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, elem_ids: torch.Tensor, elem_feats: torch.Tensor, fractions: torch.Tensor) -> torch.Tensor:
        pad_mask = elem_ids == 0  # (B, L)
        f = fractions.unsqueeze(-1)  # (B, L, 1)
        frac_enc = torch.cat([f, torch.log1p(f * 10.0), torch.sin(f * np.pi), torch.cos(f * np.pi)], dim=-1)

        token = torch.cat([self.elem_emb(elem_ids), self.prop_proj(elem_feats)], dim=-1)
        token = self.in_norm(token + self.frac_proj(frac_enc))
        h = self.encoder(token, src_key_padding_mask=pad_mask)

        # Stoichiometry-weighted + attention-weighted pooling
        valid = (~pad_mask).float().unsqueeze(-1)
        stoich_pool = (h * fractions.unsqueeze(-1) * valid).sum(dim=1)
        scores = self.attn_pool(h).masked_fill(pad_mask.unsqueeze(-1), -1e9)
        weights = torch.softmax(scores, dim=1)
        attn_pool = (h * weights).sum(dim=1)

        pooled = torch.cat([stoich_pool, attn_pool], dim=-1)
        return self.head(pooled).squeeze(-1)


def _predict_batches(model: CrabNetRegressor, elem_ids: torch.Tensor, elem_feats: torch.Tensor,
                     fractions: torch.Tensor, mean: float, std: float,
                     task: str = "regression", batch_size: int = 512) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(elem_ids), batch_size):
            out = model(elem_ids[i:i + batch_size], elem_feats[i:i + batch_size], fractions[i:i + batch_size])
            vals = torch.sigmoid(out) if task == "classification" else out
            preds.append(vals.cpu().numpy())
    arr = np.concatenate(preds)
    return arr if task == "classification" else arr * std + mean


def train_property(prop: str, epochs: int = 25, batch_size: int = 256, lr: float = 2e-3) -> dict:
    """Train CrabNet on the 80/10/10 split and return benchmark metrics."""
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
    elem_ids, elem_feats, fractions = encode_compositions(formulas)
    mean = 0.0 if task == "classification" else float(y[train_idx].mean())
    std = 1.0 if task == "classification" else (float(y[train_idx].std()) or 1.0)

    model = CrabNetRegressor()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, int(np.ceil(len(train_idx) / batch_size)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps)
    rng = np.random.default_rng(SEED)

    best_val = float("inf")
    best_state = None
    peak_rss = proc.memory_info().rss

    for epoch in range(epochs):
        model.train()
        order = rng.permutation(train_idx)
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            pred = model(elem_ids[idx], elem_feats[idx], fractions[idx])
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
        val_pred = _predict_batches(model, elem_ids[val_idx], elem_feats[val_idx], fractions[val_idx], mean, std, task=task)
        val_score = (1.0 - float(roc_auc_score(y[val_idx], val_pred))) if task == "classification" else float(mean_absolute_error(y[val_idx], val_pred))
        if val_score < best_val:
            best_val = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t_start
    ram_mb = max(0.0, (peak_rss - start_rss) / 1e6)
    model.load_state_dict(best_state)

    t_inf = time.perf_counter()
    test_pred = _predict_batches(model, elem_ids[test_idx], elem_feats[test_idx], fractions[test_idx], mean, std, task=task)
    infer_s = time.perf_counter() - t_inf

    (ROOT / "models").mkdir(exist_ok=True)
    save_path = ROOT / "models" / f"{prop}_crabnet.pt"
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


@lru_cache(maxsize=8)
def load_crabnet(prop: str) -> tuple[CrabNetRegressor, float, float, str]:
    ckpt = torch.load(ROOT / "models" / f"{prop}_crabnet.pt", map_location="cpu", weights_only=True)
    model = CrabNetRegressor()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    task = ckpt.get("task", PROPERTIES[prop]["task"])
    return model, float(ckpt["mean"]), float(ckpt["std"]), task


def predict_crabnet(prop: str, formula: str) -> float:
    model, mean, std, task = load_crabnet(prop)
    elem_ids, elem_feats, fractions = encode_compositions([formula])
    return float(_predict_batches(model, elem_ids, elem_feats, fractions, mean, std, task=task)[0])


def train_all_and_update_results() -> None:
    results_path = ROOT / "models" / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {"machine": "CPU", "properties": {}}
    for prop in PROPERTIES:
        metrics = train_property(prop)
        results["properties"][prop]["models"]["crabnet"] = metrics
        if PROPERTIES[prop]["task"] == "classification":
            print(f"{prop:18s}CrabNet         AUC={metrics['roc_auc']:.3f} Acc={metrics['accuracy']:.3f} "
                  f"time={metrics['train_s']:.1f}s size={metrics['size_mb']:.2f}MB")
        else:
            print(f"{prop:18s}CrabNet         MAE={metrics['mae']:.3f} R2={metrics['r2']:.3f} "
                  f"MAD:MAE={metrics['mad_mae']:.2f} time={metrics['train_s']:.1f}s size={metrics['size_mb']:.2f}MB")
    results_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    train_all_and_update_results()
