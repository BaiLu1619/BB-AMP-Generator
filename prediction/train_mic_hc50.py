"""MIC_HC50 sequence predictors, then modification features."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import esm
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
from torch import nn
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "mic_hc50"
ALPHAS = (0.1, 1.0, 10.0, 100.0)
MAX_EPOCHS = 6
PATIENCE = 2
MOD_KEYS = ("amidated", "acetylated", "has_d", "d_fraction")
MIC_SPEARMAN_MIN = 0.60
HC50_SPEARMAN_MIN = 0.50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PeptideSet(Dataset):
    def __init__(self, rows, use_mod):
        self.rows = rows
        self.use_mod = use_mod

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        mods = [float(row[key]) for key in MOD_KEYS] if self.use_mod else [0.0, 0.0, 0.0, 0.0]
        return row["sequence"], mods, float(row["y"])


def collate(batch, alphabet):
    sequences, mods, targets = zip(*batch)
    converter = alphabet.get_batch_converter()
    _, _, tokens = converter([(str(i), seq) for i, seq in enumerate(sequences)])
    return tokens, torch.tensor(mods, dtype=torch.float32), torch.tensor(targets, dtype=torch.float32)


def load_rows(task):
    rows = list(csv.DictReader((OUT / f"{task}_split.csv").open()))
    grouped = {"train": [], "val": [], "test": [], "generation_test_holdout": []}
    for row in rows:
        grouped[row["split"]].append(row)
    return grouped


def metrics(y_true, y_pred):
    rho = spearmanr(y_true, y_pred).correlation
    return dict(
        mae=float(mean_absolute_error(y_true, y_pred)),
        rmse=float(mean_squared_error(y_true, y_pred) ** 0.5),
        spearman=float(rho) if rho == rho else None,
        n=int(len(y_true)),
    )


def better(candidate, baseline):
    return candidate["mae"] <= baseline["mae"] and (candidate["spearman"] or -1) >= (baseline["spearman"] or -1)


@torch.no_grad()
def embed(model, alphabet, rows, batch_size=16):
    model.eval()
    loader = DataLoader(
        PeptideSet(rows, False),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate(b, alphabet),
    )
    features, targets = [], []
    for tokens, _, y in loader:
        tokens = tokens.to(DEVICE)
        out = model(tokens, repr_layers=[model.num_layers], return_contacts=False)
        hidden = out["representations"][model.num_layers]
        mask = (tokens != alphabet.padding_idx) & (tokens != alphabet.cls_idx) & (tokens != alphabet.eos_idx)
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        features.append(pooled.cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(features), np.concatenate(targets)


def mod_matrix(rows):
    return np.array([[float(row[key]) for key in MOD_KEYS] for row in rows], dtype=float)


class FineTuneModel(nn.Module):
    def __init__(self, backbone, use_mod):
        super().__init__()
        self.backbone = backbone
        self.use_mod = use_mod
        width = backbone.embed_dim + (len(MOD_KEYS) if use_mod else 0)
        self.head = nn.Linear(width, 1)
        for param in self.backbone.parameters():
            param.requires_grad = False
        for layer in self.backbone.layers[-2:]:
            for param in layer.parameters():
                param.requires_grad = True
        if hasattr(self.backbone, "emb_layer_norm_after") and self.backbone.emb_layer_norm_after is not None:
            for param in self.backbone.emb_layer_norm_after.parameters():
                param.requires_grad = True

    def forward(self, tokens, alphabet, mods):
        out = self.backbone(tokens, repr_layers=[self.backbone.num_layers], return_contacts=False)
        hidden = out["representations"][self.backbone.num_layers]
        mask = (tokens != alphabet.padding_idx) & (tokens != alphabet.cls_idx) & (tokens != alphabet.eos_idx)
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        if self.use_mod:
            pooled = torch.cat((pooled, mods), 1)
        return self.head(pooled).squeeze(-1)


def predict_finetune(model, alphabet, rows, batch_size=8):
    model.eval()
    loader = DataLoader(
        PeptideSet(rows, model.use_mod),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate(b, alphabet),
    )
    preds, targets = [], []
    with torch.no_grad():
        for tokens, mods, y in loader:
            pred = model(tokens.to(DEVICE), alphabet, mods.to(DEVICE)).cpu().numpy()
            preds.append(pred)
            targets.append(y.numpy())
    return np.concatenate(targets), np.concatenate(preds)


def train_finetune(task, grouped, alphabet, use_mod, tag):
    backbone, _ = esm.pretrained.esm2_t33_650M_UR50D()
    model = FineTuneModel(backbone, use_mod).to(DEVICE)
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("head")]
    optim = torch.optim.Adam(
        [
            {"params": backbone_params, "lr": 1e-5},
            {"params": head_params, "lr": 1e-3},
        ]
    )
    train_loader = DataLoader(
        PeptideSet(grouped["train"], use_mod),
        batch_size=4,
        shuffle=True,
        collate_fn=lambda b: collate(b, alphabet),
    )
    best_state = None
    best_mae = float("inf")
    stale = 0
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        losses = []
        for tokens, mods, y in train_loader:
            tokens, mods, y = tokens.to(DEVICE), mods.to(DEVICE), y.to(DEVICE)
            optim.zero_grad()
            pred = model(tokens, alphabet, mods)
            loss = nn.functional.l1_loss(pred, y)
            loss.backward()
            optim.step()
            losses.append(float(loss.item()))
        y_val, p_val = predict_finetune(model, alphabet, grouped["val"])
        val = metrics(y_val, p_val)
        history.append(dict(epoch=epoch, train_mae=float(np.mean(losses)), val=val))
        print(task, tag, history[-1], flush=True)
        if val["mae"] < best_mae - 1e-6:
            best_mae = val["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(best_state)
    torch.save(best_state, OUT / f"{task}_{tag}.pt")
    return model, history


def fit_ridge(x_train, y_train, x_val, y_val):
    best = None
    table = []
    for alpha in ALPHAS:
        probe = Ridge(alpha=alpha)
        probe.fit(x_train, y_train)
        val = metrics(y_val, probe.predict(x_val))
        table.append(dict(alpha=alpha, val=val))
        if best is None or val["mae"] < best["val"]["mae"]:
            best = dict(alpha=alpha, val=val, model=probe)
    return best, table


def run_task(task, frozen_model, alphabet):
    grouped = load_rows(task)
    x_train, y_train = embed(frozen_model, alphabet, grouped["train"])
    x_val, y_val = embed(frozen_model, alphabet, grouped["val"])
    x_test, y_test = embed(frozen_model, alphabet, grouped["test"])
    seq_ridge, seq_table = fit_ridge(x_train, y_train, x_val, y_val)
    print(task, "sequence_ridge", seq_ridge["alpha"], seq_ridge["val"], flush=True)

    scaler = StandardScaler()
    m_train = scaler.fit_transform(mod_matrix(grouped["train"]))
    m_val = scaler.transform(mod_matrix(grouped["val"]))
    m_test = scaler.transform(mod_matrix(grouped["test"]))
    mod_ridge, mod_table = fit_ridge(
        np.concatenate((x_train, m_train), 1),
        y_train,
        np.concatenate((x_val, m_val), 1),
        y_val,
    )
    print(task, "modification_ridge", mod_ridge["alpha"], mod_ridge["val"], flush=True)

    frozen_model.cpu()
    torch.cuda.empty_cache()
    seq_ft, seq_hist = train_finetune(task, grouped, alphabet, False, "sequence_finetune")
    y_val_s, p_val_s = predict_finetune(seq_ft, alphabet, grouped["val"])
    seq_ft_val = metrics(y_val_s, p_val_s)
    retain_seq_ft = better(seq_ft_val, seq_ridge["val"])
    seq_choice = "sequence_finetune" if retain_seq_ft else "sequence_ridge"
    seq_val = seq_ft_val if retain_seq_ft else seq_ridge["val"]

    seq_ft.cpu()
    torch.cuda.empty_cache()
    mod_ft, mod_hist = train_finetune(task, grouped, alphabet, True, "modification_finetune")
    y_val_m, p_val_m = predict_finetune(mod_ft, alphabet, grouped["val"])
    mod_ft_val = metrics(y_val_m, p_val_m)
    retain_mod_ft = better(mod_ft_val, mod_ridge["val"])
    mod_choice = "modification_finetune" if retain_mod_ft else "modification_ridge"
    mod_val = mod_ft_val if retain_mod_ft else mod_ridge["val"]
    retain_modification = better(mod_val, seq_val)
    selected = mod_choice if retain_modification else seq_choice

    def ridge_predict(bundle, x, mods=None):
        feat = x if mods is None else np.concatenate((x, mods), 1)
        return bundle["model"].predict(feat)

    seq_ft.to(DEVICE)
    y_test_s, p_test_s = predict_finetune(seq_ft, alphabet, grouped["test"])
    seq_ft.cpu()
    torch.cuda.empty_cache()
    mod_ft.to(DEVICE)
    y_test_m, p_test_m = predict_finetune(mod_ft, alphabet, grouped["test"])
    mod_ft.cpu()
    torch.cuda.empty_cache()
    tests = dict(
        sequence_ridge=metrics(y_test, ridge_predict(seq_ridge, x_test)),
        sequence_finetune=metrics(y_test_s, p_test_s),
        modification_ridge=metrics(y_test, ridge_predict(mod_ridge, x_test, m_test)),
        modification_finetune=metrics(y_test_m, p_test_m),
    )
    selected_test = tests[selected]
    spearman_min = MIC_SPEARMAN_MIN if task == "ecoli_mic" else HC50_SPEARMAN_MIN
    usable = (selected_test["spearman"] or -1) >= spearman_min

    holdout = None
    if grouped["generation_test_holdout"]:
        frozen_model.to(DEVICE)
        seq_ft.cpu()
        mod_ft.cpu()
        torch.cuda.empty_cache()
        x_h, y_h = embed(frozen_model, alphabet, grouped["generation_test_holdout"])
        m_h = scaler.transform(mod_matrix(grouped["generation_test_holdout"]))
        frozen_model.cpu()
        torch.cuda.empty_cache()
        seq_ft.to(DEVICE)
        y_h2, p_h_s = predict_finetune(seq_ft, alphabet, grouped["generation_test_holdout"])
        seq_ft.cpu()
        torch.cuda.empty_cache()
        mod_ft.to(DEVICE)
        _, p_h_m = predict_finetune(mod_ft, alphabet, grouped["generation_test_holdout"])
        mod_ft.cpu()
        holdout = dict(
            sequence_ridge=metrics(y_h, ridge_predict(seq_ridge, x_h)),
            sequence_finetune=metrics(y_h2, p_h_s),
            modification_ridge=metrics(y_h, ridge_predict(mod_ridge, x_h, m_h)),
            modification_finetune=metrics(y_h2, p_h_m),
        )
        seq_ft.cpu()
        mod_ft.cpu()

    return dict(
        n={k: len(v) for k, v in grouped.items()},
        sequence_ridge=dict(alpha=seq_ridge["alpha"], table=seq_table, val=seq_ridge["val"], test=tests["sequence_ridge"]),
        sequence_finetune=dict(history=seq_hist, val=seq_ft_val, test=tests["sequence_finetune"]),
        modification_ridge=dict(alpha=mod_ridge["alpha"], table=mod_table, val=mod_ridge["val"], test=tests["modification_ridge"]),
        modification_finetune=dict(history=mod_hist, val=mod_ft_val, test=tests["modification_finetune"]),
        retain_sequence_finetune=retain_seq_ft,
        retain_modification_finetune=retain_mod_ft,
        sequence_choice=seq_choice,
        modification_choice=mod_choice,
        retain_modification=retain_modification,
        selected=selected,
        selected_test=selected_test,
        usable_for_multiobjective=usable,
        spearman_min=spearman_min,
        generation_test_holdout=holdout,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen_model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    frozen_model = frozen_model.to(DEVICE).eval()
    report = {}
    for task in ("ecoli_mic", "hc50"):
        report[task] = run_task(task, frozen_model, alphabet)
        frozen_model.to(DEVICE).eval()
        torch.cuda.empty_cache()
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    brief = {
        task: dict(
            selected=row["selected"],
            retain_modification=row["retain_modification"],
            selected_test=row["selected_test"],
            usable=row["usable_for_multiobjective"],
        )
        for task, row in report.items()
    }
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
