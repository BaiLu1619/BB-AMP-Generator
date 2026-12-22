"""Add external labels to MIC_HC50 train only, then retrain selected predictors."""
from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import esm
import numpy as np
import torch
from torch.utils.data import DataLoader

from train_mic_hc50 import (
    DEVICE,
    FineTuneModel,
    PeptideSet,
    better,
    collate,
    load_rows,
    metrics,
    predict_finetune,
)
from split_predictor_finetune import identity, kmers

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "predictor_optimization"
AA = set("ACDEFGHIKLMNPQRSTVWY")
MAX_EPOCHS = 6
PATIENCE = 2
SELECTED_VAL = {
    "ecoli_mic": dict(mae=0.5502544045448303, spearman=0.5774019566896221),
    "hc50": dict(mae=0.46623706817626953, spearman=0.45480744919257415),
}
HC50_RE = re.compile(
    r"HC50\s*[=:]\s*([0-9]*\.?[0-9]+)\s*(?:±\s*[0-9.]+\s*)?(μM|µM|uM|μg/ml|µg/ml|ug/ml)",
    re.I,
)


def eligible(sequence):
    text = (sequence or "").strip()
    upper = text.upper()
    if 1 <= len(upper) <= 64 and set(upper) <= AA:
        return upper
    return None


def blocked_sequences(grouped):
    seqs = []
    for split in ("val", "test", "generation_test_holdout"):
        seqs.extend(row["sequence"] for row in grouped[split])
    return seqs


def too_close(sequence, blocked, index):
    qk = kmers(sequence)
    candidates = set()
    if len(sequence) < 8:
        candidates.update(range(len(blocked)))
    else:
        for token in qk:
            candidates.update(index.get(token, ()))
    for i in candidates:
        other = blocked[i]
        if min(len(sequence), len(other)) / max(len(sequence), len(other)) < 0.60:
            continue
        if identity(sequence, other) >= 0.60:
            return True
    return False


def build_index(sequences):
    index = defaultdict(list)
    for i, seq in enumerate(sequences):
        for token in kmers(seq):
            index[token].append(i)
    return index


def mol_weight(sequence):
    weights = {
        "A": 89.09, "C": 121.16, "D": 133.10, "E": 147.13, "F": 165.19,
        "G": 75.07, "H": 155.16, "I": 131.17, "K": 146.19, "L": 131.17,
        "M": 149.21, "N": 132.12, "P": 115.13, "Q": 146.15, "R": 174.20,
        "S": 105.09, "T": 119.12, "V": 117.15, "W": 204.23, "Y": 181.19,
    }
    return sum(weights[ch] for ch in sequence) - 18.015 * (len(sequence) - 1)


def extra_mic_rows(grouped):
    blocked = blocked_sequences(grouped)
    index = build_index(blocked)
    known = {row["sequence"] for rows in grouped.values() for row in rows}
    extras = []
    path = OUT / "data" / "grampa.csv"
    with path.open() as handle:
        for row in csv.DictReader(handle):
            if row["bacterium"] != "E. coli":
                continue
            if row.get("has_unusual_modification") == "True":
                continue
            sequence = eligible(row["sequence"])
            if sequence is None or sequence in known:
                continue
            try:
                value = float(row["value"])
            except ValueError:
                continue
            if not math.isfinite(value):
                continue
            if too_close(sequence, blocked, index):
                continue
            extras.append(
                dict(
                    source_id=f"grampa_{len(extras)}",
                    sequence=sequence,
                    raw_sequence=row["sequence"],
                    amidated=int(row.get("has_cterminal_amidation") == "True"),
                    acetylated=0,
                    has_d=int(any(ch.islower() for ch in row["sequence"])),
                    d_fraction=sum(ch.islower() for ch in row["sequence"]) / max(len(sequence), 1),
                    y=value,
                    split="train",
                )
            )
            known.add(sequence)
    return extras


def extra_hc50_rows(grouped):
    blocked = blocked_sequences(grouped)
    index = build_index(blocked)
    known = {row["sequence"] for rows in grouped.values() for row in rows}
    extras = []
    path = OUT / "data" / "Hemolytik2_complete_data.csv"
    with path.open(encoding="utf-8", errors="replace") as handle:
        for row in csv.DictReader(handle):
            activity = row.get("activity") or ""
            if ">" in activity or "<" in activity or "~" in activity:
                continue
            match = HC50_RE.search(activity)
            if not match:
                continue
            sequence = eligible(row.get("seq"))
            if sequence is None or sequence in known:
                continue
            value = float(match.group(1))
            unit = match.group(2).lower().replace("µ", "μ")
            if "g/ml" in unit:
                value = value * 1000.0 / mol_weight(sequence)
            if not math.isfinite(value) or value <= 0:
                continue
            if too_close(sequence, blocked, index):
                continue
            cter = (row.get("cter") or "").lower()
            nter = (row.get("nter") or "").lower()
            extras.append(
                dict(
                    source_id=f"hemolytik2_{row.get('id')}",
                    sequence=sequence,
                    raw_sequence=row.get("seq"),
                    amidated=int("amid" in cter),
                    acetylated=int("acet" in nter),
                    has_d=int((row.get("ldmix") or "").upper() in {"D", "MIX"}),
                    d_fraction=0.0,
                    y=math.log10(value),
                    split="train",
                )
            )
            known.add(sequence)
    return extras


def train_finetune(task, train_rows, val_rows, alphabet, use_mod, tag):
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
        PeptideSet(train_rows, use_mod),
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
            loss = torch.nn.functional.l1_loss(pred, y)
            loss.backward()
            optim.step()
            losses.append(float(loss.item()))
        y_val, p_val = predict_finetune(model, alphabet, val_rows)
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


def run_task(task, extras, use_mod, tag, alphabet):
    grouped = load_rows(task)
    train_rows = grouped["train"] + extras
    print(task, "train", len(grouped["train"]), "extra", len(extras), flush=True)
    model, history = train_finetune(task, train_rows, grouped["val"], alphabet, use_mod, tag)
    y_val, p_val = predict_finetune(model, alphabet, grouped["val"])
    val = metrics(y_val, p_val)
    retain = better(val, SELECTED_VAL[task])
    model.cpu()
    torch.cuda.empty_cache()
    return dict(
        n_train=len(grouped["train"]),
        n_extra=len(extras),
        history=history,
        val=val,
        retain=retain,
        selected=tag if retain else ("modification_finetune" if task == "ecoli_mic" else "sequence_finetune"),
        selected_val=val if retain else SELECTED_VAL[task],
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    mic_extra = extra_mic_rows(load_rows("ecoli_mic"))
    hc50_extra = extra_hc50_rows(load_rows("hc50"))
    report = dict(
        extra_counts=dict(ecoli_mic=len(mic_extra), hc50=len(hc50_extra)),
        ecoli_mic=run_task("ecoli_mic", mic_extra, True, "expanded_modification_finetune", alphabet),
        hc50=run_task("hc50", hc50_extra, False, "expanded_sequence_finetune", alphabet),
    )
    (OUT / "expand_val.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] if k == "extra_counts" else dict(val=report[k]["val"], retain=report[k]["retain"]) for k in report}, indent=2))


if __name__ == "__main__":
    main()
