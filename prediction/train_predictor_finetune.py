"""V020 frozen ESM probe versus last-layer fine-tuning."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import esm
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr
from torch import nn
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "predictor_finetune"
ALPHAS = (0.1, 1.0, 10.0, 100.0)
MAX_EPOCHS = 6
PATIENCE = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PeptideSet(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return row["sequence"], float(row["y"])


def collate(batch, alphabet):
    sequences, targets = zip(*batch)
    converter = alphabet.get_batch_converter()
    _, _, tokens = converter([(str(i), seq) for i, seq in enumerate(sequences)])
    return tokens, torch.tensor(targets, dtype=torch.float32)


def load_rows(task: str):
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


@torch.no_grad()
def embed(model, alphabet, rows, batch_size=16):
    model.eval()
    loader = DataLoader(PeptideSet(rows), batch_size=batch_size, shuffle=False, collate_fn=lambda b: collate(b, alphabet))
    features, targets = [], []
    for tokens, y in loader:
        tokens = tokens.to(DEVICE)
        out = model(tokens, repr_layers=[model.num_layers], return_contacts=False)
        hidden = out["representations"][model.num_layers]
        mask = (tokens != alphabet.padding_idx) & (tokens != alphabet.cls_idx) & (tokens != alphabet.eos_idx)
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        features.append(pooled.cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(features), np.concatenate(targets)


class FineTuneModel(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim, 1)
        for param in self.backbone.parameters():
            param.requires_grad = False
        for layer in self.backbone.layers[-2:]:
            for param in layer.parameters():
                param.requires_grad = True
        if hasattr(self.backbone, "emb_layer_norm_after") and self.backbone.emb_layer_norm_after is not None:
            for param in self.backbone.emb_layer_norm_after.parameters():
                param.requires_grad = True

    def forward(self, tokens, alphabet):
        out = self.backbone(tokens, repr_layers=[self.backbone.num_layers], return_contacts=False)
        hidden = out["representations"][self.backbone.num_layers]
        mask = (tokens != alphabet.padding_idx) & (tokens != alphabet.cls_idx) & (tokens != alphabet.eos_idx)
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.head(pooled).squeeze(-1)


def predict_finetune(model, alphabet, rows, batch_size=8):
    model.eval()
    loader = DataLoader(PeptideSet(rows), batch_size=batch_size, shuffle=False, collate_fn=lambda b: collate(b, alphabet))
    preds, targets = [], []
    with torch.no_grad():
        for tokens, y in loader:
            pred = model(tokens.to(DEVICE), alphabet).cpu().numpy()
            preds.append(pred)
            targets.append(y.numpy())
    return np.concatenate(targets), np.concatenate(preds)


def train_finetune(task, grouped, alphabet):
    backbone, _ = esm.pretrained.esm2_t33_650M_UR50D()
    model = FineTuneModel(backbone).to(DEVICE)
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("head")]
    optim = torch.optim.Adam(
        [
            {"params": backbone_params, "lr": 1e-5},
            {"params": head_params, "lr": 1e-3},
        ]
    )
    train_loader = DataLoader(
        PeptideSet(grouped["train"]),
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
        for tokens, y in train_loader:
            tokens, y = tokens.to(DEVICE), y.to(DEVICE)
            optim.zero_grad()
            pred = model(tokens, alphabet)
            loss = nn.functional.l1_loss(pred, y)
            loss.backward()
            optim.step()
            losses.append(float(loss.item()))
        y_val, p_val = predict_finetune(model, alphabet, grouped["val"])
        val = metrics(y_val, p_val)
        history.append(dict(epoch=epoch, train_mae=float(np.mean(losses)), val=val))
        print(task, "finetune", history[-1], flush=True)
        if val["mae"] < best_mae - 1e-6:
            best_mae = val["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(best_state)
    torch.save(best_state, OUT / f"{task}_finetune.pt")
    return model, history


def run_task(task, frozen_model, alphabet):
    grouped = load_rows(task)
    x_train, y_train = embed(frozen_model, alphabet, grouped["train"])
    x_val, y_val = embed(frozen_model, alphabet, grouped["val"])
    x_test, y_test = embed(frozen_model, alphabet, grouped["test"])
    best = None
    ridge_table = []
    for alpha in ALPHAS:
        probe = Ridge(alpha=alpha)
        probe.fit(x_train, y_train)
        val = metrics(y_val, probe.predict(x_val))
        ridge_table.append(dict(alpha=alpha, val=val))
        if best is None or val["mae"] < best["val"]["mae"]:
            best = dict(alpha=alpha, val=val, model=probe)
    frozen_test = metrics(y_test, best["model"].predict(x_test))
    print(task, "frozen", best["alpha"], best["val"], frozen_test, flush=True)

    frozen_model.cpu()
    torch.cuda.empty_cache()
    ft_model, history = train_finetune(task, grouped, alphabet)
    y_val_ft, p_val_ft = predict_finetune(ft_model, alphabet, grouped["val"])
    y_test_ft, p_test_ft = predict_finetune(ft_model, alphabet, grouped["test"])
    finetune_val = metrics(y_val_ft, p_val_ft)
    finetune_test = metrics(y_test_ft, p_test_ft)
    retain = finetune_val["mae"] <= best["val"]["mae"] and (
        finetune_val["spearman"] or -1
    ) >= (best["val"]["spearman"] or -1)
    holdout = None
    ft_model.cpu()
    frozen_model.to(DEVICE)
    torch.cuda.empty_cache()
    if grouped["generation_test_holdout"]:
        x_h, y_h = embed(frozen_model, alphabet, grouped["generation_test_holdout"])
        ft_model.to(DEVICE)
        y_h2, p_h = predict_finetune(ft_model, alphabet, grouped["generation_test_holdout"])
        ft_model.cpu()
        holdout = dict(
            frozen=metrics(y_h, best["model"].predict(x_h)),
            finetune=metrics(y_h2, p_h),
        )
    return dict(
        n= {k: len(v) for k, v in grouped.items()},
        ridge_selection=ridge_table,
        frozen=dict(alpha=best["alpha"], val=best["val"], test=frozen_test),
        finetune=dict(history=history, val=finetune_val, test=finetune_test),
        retain_finetune=retain,
        generation_test_holdout=holdout,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen_model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    frozen_model = frozen_model.to(DEVICE).eval()
    report = {}
    for task in ("ecoli_mic", "hc50"):
        report[task] = run_task(task, frozen_model, alphabet)
        # free fine-tune memory before next task
        torch.cuda.empty_cache()
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: dict(retain=v["retain_finetune"], frozen_test=v["frozen"]["test"], finetune_test=v["finetune"]["test"]) for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main()
