"""Richer modification encoding: uppercase ESM tokens plus D-site pooled embedding."""
from __future__ import annotations

import json
from pathlib import Path

import esm
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from train_mic_hc50 import DEVICE, PeptideSet, better, collate, load_rows, metrics
from expand_predictor_data import SELECTED_VAL

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "predictor_optimization"
MAX_EPOCHS = 6
PATIENCE = 2


class SiteAwareModel(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim * 2 + 4, 1)
        for param in self.backbone.parameters():
            param.requires_grad = False
        for layer in self.backbone.layers[-2:]:
            for param in layer.parameters():
                param.requires_grad = True
        if hasattr(self.backbone, "emb_layer_norm_after") and self.backbone.emb_layer_norm_after is not None:
            for param in self.backbone.emb_layer_norm_after.parameters():
                param.requires_grad = True

    def forward(self, tokens, alphabet, mods, d_mask):
        out = self.backbone(tokens, repr_layers=[self.backbone.num_layers], return_contacts=False)
        hidden = out["representations"][self.backbone.num_layers]
        mask = (tokens != alphabet.padding_idx) & (tokens != alphabet.cls_idx) & (tokens != alphabet.eos_idx)
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        d_hidden = hidden[:, 1 : 1 + d_mask.size(1)]
        d_pooled = (d_hidden * d_mask.unsqueeze(-1)).sum(1) / d_mask.sum(1, keepdim=True).clamp(min=1)
        return self.head(torch.cat((pooled, d_pooled, mods), 1)).squeeze(-1)


def collate_sites(batch, alphabet):
    sequences, mods, targets = zip(*batch)
    tokens, mods, targets = collate(batch, alphabet)
    width = tokens.size(1) - 2
    d_mask = torch.zeros(len(sequences), width)
    # PeptideSet stores uppercase sequence; D sites come from the original rows via mods only.
    return tokens, mods, targets, d_mask


class SiteSet(PeptideSet):
    def __getitem__(self, index):
        row = self.rows[index]
        mods = [float(row[key]) for key in ("amidated", "acetylated", "has_d", "d_fraction")]
        raw = row.get("raw_sequence") or row["sequence"]
        return row["sequence"], mods, float(row["y"]), raw


def collate_raw(batch, alphabet):
    sequences, mods, targets, raws = zip(*batch)
    converter = alphabet.get_batch_converter()
    _, _, tokens = converter([(str(i), seq) for i, seq in enumerate(sequences)])
    width = max(len(seq) for seq in sequences)
    d_mask = torch.zeros(len(sequences), width)
    for i, raw in enumerate(raws):
        for j, ch in enumerate(raw[:width]):
            if ch.islower():
                d_mask[i, j] = 1.0
    return tokens, torch.tensor(mods, dtype=torch.float32), torch.tensor(targets, dtype=torch.float32), d_mask


@torch.no_grad()
def predict(model, alphabet, rows, batch_size=8):
    model.eval()
    loader = DataLoader(SiteSet(rows, True), batch_size=batch_size, shuffle=False, collate_fn=lambda b: collate_raw(b, alphabet))
    preds, targets = [], []
    for tokens, mods, y, d_mask in loader:
        pred = model(tokens.to(DEVICE), alphabet, mods.to(DEVICE), d_mask.to(DEVICE)).cpu().numpy()
        preds.append(pred)
        targets.append(y.numpy())
    return np.concatenate(targets), np.concatenate(preds)


def train_task(task, alphabet, current_val):
    grouped = load_rows(task)
    backbone, _ = esm.pretrained.esm2_t33_650M_UR50D()
    model = SiteAwareModel(backbone).to(DEVICE)
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("head")]
    optim = torch.optim.Adam([{"params": backbone_params, "lr": 1e-5}, {"params": head_params, "lr": 1e-3}])
    loader = DataLoader(SiteSet(grouped["train"], True), batch_size=4, shuffle=True, collate_fn=lambda b: collate_raw(b, alphabet))
    best_state = None
    best_mae = float("inf")
    stale = 0
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        losses = []
        for tokens, mods, y, d_mask in loader:
            tokens, mods, y, d_mask = tokens.to(DEVICE), mods.to(DEVICE), y.to(DEVICE), d_mask.to(DEVICE)
            optim.zero_grad()
            pred = model(tokens, alphabet, mods, d_mask)
            loss = nn.functional.l1_loss(pred, y)
            loss.backward()
            optim.step()
            losses.append(float(loss.item()))
        y_val, p_val = predict(model, alphabet, grouped["val"])
        val = metrics(y_val, p_val)
        history.append(dict(epoch=epoch, train_mae=float(np.mean(losses)), val=val))
        print(task, history[-1], flush=True)
        if val["mae"] < best_mae - 1e-6:
            best_mae = val["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(best_state)
    torch.save(best_state, OUT / f"{task}_site_aware.pt")
    y_val, p_val = predict(model, alphabet, grouped["val"])
    val = metrics(y_val, p_val)
    retain = better(val, current_val)
    model.cpu()
    torch.cuda.empty_cache()
    return dict(history=history, val=val, retain=retain, selected_val=val if retain else current_val)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    expand = json.loads((OUT / "expand_val.json").read_text())
    _, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    report = {}
    for task in ("ecoli_mic", "hc50"):
        current = expand[task]["selected_val"]
        report[task] = train_task(task, alphabet, current)
    (OUT / "modencode_val.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: dict(val=v["val"], retain=v["retain"]) for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main()
