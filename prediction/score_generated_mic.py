"""Score frozen V016 generators with the retained E. coli MIC model."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import esm
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
GRAPH = PROJECT / "generation"
sys.path.insert(0, str(GRAPH))

from audit_latent import encode_rep, load_rep  # noqa: E402
from flow import Velocity, integrate  # noqa: E402
from graphs import read_records  # noqa: E402
from model import flatten, unpack  # noqa: E402
from generation_stage import EVAL_STEPS, batched_predict, rep_predict  # noqa: E402

OUT = HERE / "results" / "generated_mic"
FLOW = GRAPH / "results" / "main_generator"
ENCODER = PROJECT / "models" / "encoder.pt"
MIC_WEIGHT = HERE / "results" / "predictor_finetune" / "ecoli_mic_finetune.pt"
SPLIT = HERE / "results" / "predictor_finetune" / "ecoli_mic_split.csv"
ARMS = ("cfm", "endpoint", "bb")
SEEDS = (17, 18, 19)
SUCCESS = 1.0
HV_REF = 2.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Rows(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        return self.sequences[index]


def collate(batch, alphabet):
    converter = alphabet.get_batch_converter()
    _, _, tokens = converter([(str(i), seq) for i, seq in enumerate(batch)])
    return tokens


class FineTuneModel(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim, 1)

    def forward(self, tokens, alphabet):
        out = self.backbone(tokens, repr_layers=[self.backbone.num_layers], return_contacts=False)
        hidden = out["representations"][self.backbone.num_layers]
        mask = (tokens != alphabet.padding_idx) & (tokens != alphabet.cls_idx) & (tokens != alphabet.eos_idx)
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.head(pooled).squeeze(-1)


def hypervolume_1d(values, reference=HV_REF):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0 or finite.min() >= reference:
        return 0.0
    return float(reference - finite.min())


def wasserstein_1d(left, right):
    a = np.sort(np.asarray(left, dtype=float))
    b = np.sort(np.asarray(right, dtype=float))
    grid = np.linspace(0.0, 1.0, max(len(a), len(b)))
    qa = np.interp(grid, np.linspace(0.0, 1.0, len(a)), a)
    qb = np.interp(grid, np.linspace(0.0, 1.0, len(b)), b)
    return float(np.sqrt(np.mean((qa - qb) ** 2)))


def score_sequences(model, alphabet, sequences):
    unique = list(dict.fromkeys(sequences))
    loader = DataLoader(Rows(unique), batch_size=16, collate_fn=lambda batch: collate(batch, alphabet))
    predicted = []
    model.eval()
    with torch.no_grad():
        for tokens in loader:
            predicted.append(model(tokens.to(DEVICE), alphabet).cpu().numpy())
    lookup = dict(zip(unique, np.concatenate(predicted)))
    return np.array([lookup[seq] for seq in sequences], dtype=float)


def load_mic():
    backbone, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = FineTuneModel(backbone).to(DEVICE)
    state = torch.load(MIC_WEIGHT, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    reference_sequences = []
    with SPLIT.open() as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "train" and float(row["y"]) <= SUCCESS:
                reference_sequences.append(row["sequence"])
    return model, alphabet, score_sequences(model, alphabet, reference_sequences)


def generate():
    records, _ = read_records()
    source = [peptide for _, peptide in records["source_val"]]
    target = [peptide for _, peptide in records["target_val"]]
    encoder, vocabs, peptide_batch = load_rep(ENCODER, DEVICE)
    origin = flatten(encode_rep(encoder, source, vocabs, peptide_batch, DEVICE)).to(DEVICE)
    condition = torch.tensor([peptide.condition() for peptide in target], dtype=torch.float, device=DEVICE)
    rows = []
    for seed in SEEDS:
        generator = torch.Generator(device="cpu").manual_seed(seed + 7)
        choice = torch.randint(len(origin), (len(target),), generator=generator)
        fixed = origin[choice]
        for arm in ARMS:
            net = Velocity().to(DEVICE).eval()
            net.load_state_dict(torch.load(FLOW / f"{arm}_s{seed}.pt", map_location=DEVICE, weights_only=True))
            end, action = integrate(net, fixed, condition, EVAL_STEPS)
            decoded = batched_predict(lambda z: rep_predict(encoder, z, vocabs), unpack(end))
            for peptide, wanted in zip(decoded, condition.tolist()):
                rows.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        action=float(action),
                        accepted=int(peptide is not None),
                        condition_exact=int(peptide is not None and peptide.condition() == wanted),
                        sequence="" if peptide is None else peptide.seq,
                        has_d=0 if peptide is None else int(bool(peptide.d)),
                    )
                )
            print(seed, arm, "accepted", sum(row["accepted"] for row in rows if row["seed"] == seed and row["arm"] == arm), flush=True)
            del net
    return rows


def summarize(rows, reference):
    summary = []
    for seed in SEEDS:
        for arm in ARMS:
            chosen = [row for row in rows if row["seed"] == seed and row["arm"] == arm]
            scored = [row for row in chosen if row["accepted"] and row["log10_mic"] != ""]
            values = np.array([float(row["log10_mic"]) for row in scored])
            summary.append(
                dict(
                    seed=seed,
                    arm=arm,
                    n=len(chosen),
                    n_scored=len(values),
                    template_accept=float(np.mean([row["accepted"] for row in chosen])),
                    condition_exact=float(np.mean([row["condition_exact"] for row in chosen])),
                    has_d_rate=float(np.mean([row["has_d"] for row in scored])) if len(scored) else None,
                    mean_log10_mic=float(values.mean()),
                    success_rate=float(np.mean(values <= SUCCESS)),
                    hypervolume_1d=hypervolume_1d(values),
                    best_log10_mic=float(values.min()),
                    w2_to_reference=wasserstein_1d(values, reference),
                )
            )
    means = []
    for arm in ARMS:
        chosen = [row for row in summary if row["arm"] == arm]
        means.append(
            dict(
                arm=arm,
                template_accept=float(np.mean([row["template_accept"] for row in chosen])),
                condition_exact=float(np.mean([row["condition_exact"] for row in chosen])),
                mean_log10_mic=float(np.mean([row["mean_log10_mic"] for row in chosen])),
                success_rate=float(np.mean([row["success_rate"] for row in chosen])),
                hypervolume_1d=float(np.mean([row["hypervolume_1d"] for row in chosen])),
                w2_to_reference=float(np.mean([row["w2_to_reference"] for row in chosen])),
            )
        )
    order = {
        "by_success": sorted(ARMS, key=lambda arm: -next(row["success_rate"] for row in means if row["arm"] == arm)),
        "by_w2": sorted(ARMS, key=lambda arm: next(row["w2_to_reference"] for row in means if row["arm"] == arm)),
        "by_hypervolume": sorted(ARMS, key=lambda arm: -next(row["hypervolume_1d"] for row in means if row["arm"] == arm)),
    }
    return summary, means, order


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = generate()
    torch.cuda.empty_cache()
    model, alphabet, reference = load_mic()
    sequences = [row["sequence"] for row in rows if row["accepted"]]
    predicted = score_sequences(model, alphabet, sequences)
    cursor = 0
    for row in rows:
        if row["accepted"]:
            row["log10_mic"] = float(predicted[cursor])
            cursor += 1
        else:
            row["log10_mic"] = ""
    summary, means, order = summarize(rows, reference)
    with (OUT / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = dict(
        protocol=dict(success_log10_mic=SUCCESS, hypervolume_reference=HV_REF, reference_n=int(len(reference))),
        seeds=summary,
        means=means,
        ranking=order,
        same_ranking=order["by_success"] == order["by_w2"] == order["by_hypervolume"],
    )
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
