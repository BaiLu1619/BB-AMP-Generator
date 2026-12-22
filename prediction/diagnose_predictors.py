"""Validation-only error diagnosis for the selected MIC and HC50 predictors."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import esm
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

from train_mic_hc50 import FineTuneModel, load_rows, metrics, predict_finetune
from split_predictor_finetune import identity, kmers

HERE = Path(__file__).resolve().parent
MIC_HC50 = HERE / "results" / "mic_hc50"
OUT = HERE / "results" / "predictor_optimization"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SELECTED = {
    "ecoli_mic": ("modification_finetune", True),
    "hc50": ("sequence_finetune", False),
}


def load_selected(task, alphabet):
    tag, use_mod = SELECTED[task]
    backbone, _ = esm.pretrained.esm2_t33_650M_UR50D()
    model = FineTuneModel(backbone, use_mod)
    state = torch.load(MIC_HC50 / f"{task}_{tag}.pt", map_location="cpu")
    model.load_state_dict(state)
    return model.to(DEVICE).eval(), tag


def subset_metrics(rows, y_true, y_pred, mask):
    idx = np.flatnonzero(mask)
    if len(idx) < 8:
        return dict(n=int(len(idx)), mae=None, spearman=None)
    return metrics(y_true[idx], y_pred[idx])


def nearest_train_identity(query, train_seqs, index):
    qk = kmers(query)
    candidates = set()
    if len(query) < 8:
        candidates.update(range(len(train_seqs)))
    else:
        for kmer in qk:
            candidates.update(index.get(kmer, ()))
        if not candidates:
            return 0.0
    best = 0.0
    for i in candidates:
        other = train_seqs[i]
        if min(len(query), len(other)) / max(len(query), len(other)) < 0.60:
            continue
        best = max(best, identity(query, other))
        if best >= 0.999:
            break
    return best


def diagnose_task(task, alphabet):
    grouped = load_rows(task)
    model, tag = load_selected(task, alphabet)
    y_true, y_pred = predict_finetune(model, alphabet, grouped["val"])
    model.cpu()
    torch.cuda.empty_cache()
    rows = grouped["val"]
    abs_err = np.abs(y_true - y_pred)
    flags = {
        "all": np.ones(len(rows), dtype=bool),
        "unmodified": np.array(
            [r["amidated"] == "0" and r["acetylated"] == "0" and r["has_d"] == "0" for r in rows]
        ),
        "amidated": np.array([r["amidated"] == "1" for r in rows]),
        "acetylated": np.array([r["acetylated"] == "1" for r in rows]),
        "has_d": np.array([r["has_d"] == "1" for r in rows]),
    }
    if task == "ecoli_mic":
        flags["mic_lt_10uM"] = y_true < 1.0
    train_seqs = [r["sequence"] for r in grouped["train"]]
    index = defaultdict(list)
    for i, seq in enumerate(train_seqs):
        for kmer in kmers(seq):
            index[kmer].append(i)
    nearest = np.array(
        [nearest_train_identity(r["sequence"], train_seqs, index) for r in rows],
        dtype=float,
    )
    flags["nearest_lt_0.40"] = nearest < 0.40
    flags["nearest_0.40_0.60"] = (nearest >= 0.40) & (nearest < 0.60)
    flags["nearest_ge_0.60"] = nearest >= 0.60
    subsets = {name: subset_metrics(rows, y_true, y_pred, mask) for name, mask in flags.items()}
    rho = spearmanr(nearest, abs_err).correlation
    pred_path = OUT / f"{task}_val_predictions.csv"
    with pred_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "source_id",
                "sequence",
                "y",
                "pred",
                "abs_err",
                "amidated",
                "acetylated",
                "has_d",
                "nearest_train_identity",
            ],
        )
        writer.writeheader()
        for row, yt, yp, err, ident in zip(rows, y_true, y_pred, abs_err, nearest):
            writer.writerow(
                dict(
                    source_id=row["source_id"],
                    sequence=row["sequence"],
                    y=float(yt),
                    pred=float(yp),
                    abs_err=float(err),
                    amidated=row["amidated"],
                    acetylated=row["acetylated"],
                    has_d=row["has_d"],
                    nearest_train_identity=float(ident),
                )
            )
    return dict(
        selected=tag,
        val=metrics(y_true, y_pred),
        subsets=subsets,
        nearest_identity_mean=float(nearest.mean()),
        nearest_identity_median=float(np.median(nearest)),
        error_vs_nearest_spearman=float(rho) if rho == rho else None,
        n_val=len(rows),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    report = {}
    for task in ("ecoli_mic", "hc50"):
        report[task] = diagnose_task(task, alphabet)
        print(task, json.dumps(report[task]["subsets"], indent=2), flush=True)
    (OUT / "diagnosis.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v["val"] for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main()
