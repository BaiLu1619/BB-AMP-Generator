"""Score V010 VAE against the frozen V007 Mean-both AE. No training."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch

from audit_latent import encode_graph, latent_stats, load_graph
from device_util import resolve_device
from graphs import AA, read_records
from model import unpack

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results"


def prior_decode(model, n, device, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(n, 961, generator=generator).to(device)
    peptides = []
    for start in range(0, n, 64):
        z = unpack(noise[start:start + 64])
        peptides.extend(model.predict(z))
    decoded = [p for p in peptides if p is not None]
    lengths = Counter(len(p.seq) for p in decoded)
    amino = Counter(aa for p in decoded for aa in p.seq)
    top_aa = amino.most_common(1)[0][1] / sum(amino.values()) if amino else 1.0
    return dict(
        n=n,
        decodable=len(decoded) / n,
        distinct_lengths=len(lengths),
        length_hist=dict(lengths.most_common(8)),
        distinct_amino_acids=len(amino),
        top_amino_acid_fraction=top_aa,
        top_amino_acid=amino.most_common(1)[0][0] if amino else None,
        single_length=len(lengths) < 3,
        single_amino_acid=top_aa >= 0.90,
    )


def main():
    device = resolve_device("cuda" if torch.cuda.is_available() else "cpu")
    records, _ = read_records()
    target = [p for _, p in records["target_val"]]
    rows = []
    for seed in (17, 18, 19):
        ae_report = json.loads((RUNS / f"graph_ae_seed{seed}" / "report.json").read_text())
        vae_report = json.loads((RUNS / f"vae_seed{seed}" / "report.json").read_text())
        ae_whole = ae_report["results"]["mean_both"]["target_val"]["whole"]
        vae_whole = vae_report["results"]["mean_both"]["target_val"]["whole"]
        model = load_graph(RUNS / f"vae_seed{seed}" / "mean_both.pt", device)
        z = encode_graph(model, target, device)
        stats = latent_stats(z)
        prior = prior_decode(model, 1000, device, seed + 1000)
        row = dict(
            seed=seed,
            ae_whole=ae_whole,
            vae_whole=vae_whole,
            whole_drop_pp=100 * (ae_whole - vae_whole),
            active_units=stats["active_units_rel_1pct"],
            effective_rank=stats["effective_rank"],
            prior=prior,
            reconstruction_ok=100 * (ae_whole - vae_whole) <= 1.0,
            prior_ok=prior["decodable"] >= 0.50 and not prior["single_length"] and not prior["single_amino_acid"],
            active_ok=stats["active_units_rel_1pct"] >= 8,
        )
        row["seed_ok"] = row["reconstruction_ok"] and row["prior_ok"] and row["active_ok"]
        rows.append(row)
        del model
    decision = "use_vae_prior" if all(row["seed_ok"] for row in rows) else "keep_mean_both_ae"
    summary = dict(
        decision=decision,
        diversity_rule="decoded lengths >= 3 and the most common amino acid is below 90% of residues",
        rows=rows,
    )
    out = RUNS / "v010_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
