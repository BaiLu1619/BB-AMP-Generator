"""Figures for frozen AE latents. Does not train."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from audit_latent import encode_graph, encode_rep, load_graph, load_rep
from device_util import resolve_device
from graphs import read_records
from model import prefix

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results"
OUT = RUNS / "analysis_v009" / "figures"
SUMMARY = RUNS / "analysis_v009" / "summary.json"


def std_matrix(summary):
    names = ["REP-004", "Mean-both", "Attention-both", "Atom-only", "Residue-only"]
    keys = {
        "Mean-both": ("latent_graph", "mean_both"),
        "Attention-both": ("latent_graph", "attention_both"),
        "Atom-only": ("latent_graph", "attention_atom"),
        "Residue-only": ("latent_graph", "attention_residue"),
    }
    rows = []
    block = []
    for seed in (17, 18, 19):
        block.append(summary["latent_rep004"][f"seed{seed}"]["pooled"]["content_std"])
    rows.append(np.mean(block, axis=0))
    for name in names[1:]:
        group, key = keys[name]
        block = [summary[group][f"seed{s}"][key]["pooled"]["content_std"] for s in (17, 18, 19)]
        rows.append(np.mean(block, axis=0))
    return names, np.asarray(rows)


def peptide_content(z):
    mask = prefix(z)
    lengths = mask.sum(1).float()
    summed = (z[:, :, 1:] * mask[:, :, None]).sum(1)
    return summed / lengths[:, None].clamp_min(1), lengths


def main():
    summary = json.loads(SUMMARY.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    names, mat = std_matrix(summary)
    dims = np.arange(1, 16)
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    for i, name in enumerate(names):
        ax.plot(dims, mat[i], marker="o", ms=3.5, lw=1.4, label=name)
    ax.set_xlabel("Content dimension")
    ax.set_ylabel("Standard deviation across non-PAD residues")
    ax.set_xticks(dims)
    ax.set_title("Latent content scale, mean of seeds 17/18/19")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "content_std.png", dpi=160)
    plt.close(fig)

    device = resolve_device("cuda" if torch.cuda.is_available() else "cpu")
    records, _ = read_records()
    peptides, domains, lengths_np = [], [], []
    for key, domain in (("source_val", "natural"), ("target_val", "modified")):
        for _, peptide in records[key]:
            peptides.append(peptide)
            domains.append(domain)
    graph_model = load_graph(RUNS / "graph_ae_seed18" / "mean_both.pt", device)
    z_graph = encode_graph(graph_model, peptides, device)
    rep_model, vocabs, peptide_batch = load_rep(RUNS / "encoder_seed18" / "rep004_budget.pt", device)
    z_rep = encode_rep(rep_model, peptides, vocabs, peptide_batch, device)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
    for ax, z, title in (
        (axes[0], z_graph, "Mean-both seed 18"),
        (axes[1], z_rep, "REP-004 seed 18"),
    ):
        mask = prefix(z)
        content = z[:, :, 1:][mask].numpy()
        corr = np.corrcoef(content, rowvar=False)
        im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_title(title)
        ax.set_xlabel("Content dimension")
        ax.set_ylabel("Content dimension")
        ax.set_xticks(range(15), [str(i) for i in range(1, 16)], fontsize=7)
        ax.set_yticks(range(15), [str(i) for i in range(1, 16)], fontsize=7)
    fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04)
    fig.suptitle("Correlation of non-PAD content coordinates", fontsize=11)
    fig.savefig(OUT / "content_correlation.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
    for ax, z, title in (
        (axes[0], z_graph, "Mean-both seed 18"),
        (axes[1], z_rep, "REP-004 seed 18"),
    ):
        content, lengths = peptide_content(z)
        x = content - content.mean(0)
        _, _, vh = torch.pca_lowrank(x, q=2)
        scores = (x @ vh[:, :2]).numpy()
        lengths = lengths.numpy()
        for domain, marker in (("natural", "o"), ("modified", "^")):
            keep = np.array([d == domain for d in domains])
            sc = ax.scatter(
                scores[keep, 0],
                scores[keep, 1],
                c=lengths[keep],
                cmap="viridis",
                s=12,
                marker=marker,
                alpha=0.75,
                linewidths=0,
                label=domain,
            )
        ax.set_title(title)
        ax.set_xlabel("PC1 of mean residue content")
        ax.set_ylabel("PC2 of mean residue content")
        ax.legend(frameon=False, fontsize=8)
    fig.colorbar(sc, ax=axes, fraction=0.046, pad=0.04, label="Peptide length")
    fig.suptitle("Validation peptides, colored by length", fontsize=11)
    fig.savefig(OUT / "pca_by_length.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
