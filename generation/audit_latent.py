"""Frozen-checkpoint audits: chemistry failure strata, latent geometry, mask disagreements.

No training. Reads formal_* checkpoints and writes runs/analysis_v009/summary.json.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

from chem_validate import _try_rdkit, natural_reference, sanitize_template
from device_util import move_batch, resolve_device
from graphs import CAP, ROOT, batch, graph, read_records
from model import GraphVAE, prefix

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results"
OUT = RUNS / "latent_analysis"


def length_bin(n):
    if n <= 10:
        return "1-10"
    if n <= 20:
        return "11-20"
    if n <= 40:
        return "21-40"
    return "41-64"


def reason_bucket(reason):
    if not reason:
        return "ok"
    text = reason.lower()
    if "kekul" in text:
        return "kekulize"
    if "valence" in text:
        return "valence"
    if "aromatic" in text:
        return "aromatic"
    return "other"


def chemistry_audit(records):
    Chem = _try_rdkit()
    if Chem is None:
        raise RuntimeError("rdkit_unavailable")
    rows = []
    for split, items in records.items():
        domain = "source" if split.startswith("source") else "target"
        for pid, peptide in items:
            result = sanitize_template(Chem, peptide)
            aromatic = any(aa in "FHWY" for aa in peptide.seq)
            rows.append(
                dict(
                    id=pid,
                    split=split,
                    domain=domain,
                    length=len(peptide.seq),
                    length_bin=length_bin(len(peptide.seq)),
                    n_term=CAP[peptide.n],
                    c_term="AMIDATION" if peptide.c else "NONE",
                    has_d=bool(peptide.d),
                    aromatic=aromatic,
                    strict=bool(result["ok"]),
                    relaxed=bool(result["relaxed_ok"]),
                    reason=reason_bucket(result["reason"]),
                    seq=peptide.seq,
                )
            )
    def rate(group):
        n = len(group)
        strict = sum(r["strict"] for r in group)
        return dict(n=n, strict_ok=strict, strict_rate=strict / n if n else None)

    by = lambda key: {
        name: rate(list(group))
        for name, group in _groupby(rows, key).items()
    }
    reasons = Counter(r["reason"] for r in rows if not r["strict"])
    natural = [natural_reference(Chem, p) for _, items in records.items() for _, p in items]
    natural = [x for x in natural if x is not None]
    return dict(
        overall=rate(rows),
        reasons=dict(reasons),
        by_domain=by("domain"),
        by_length=by("length_bin"),
        by_n_term=by("n_term"),
        by_c_term=by("c_term"),
        by_has_d=by("has_d"),
        by_aromatic=by("aromatic"),
        natural_atom_count=dict(
            n=len(natural),
            ok=sum(bool(x["ok"]) for x in natural),
        ),
        rows=rows,
    )


def _groupby(rows, key):
    out = defaultdict(list)
    for row in rows:
        out[row[key]].append(row)
    return out


def load_graph(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    model = GraphVAE(
        state["width"], state["mode"], state["branch"], attr_mask=state.get("attr_mask", ())
    ).to(device).eval()
    model.load_state_dict(state["vae"])
    return model


@torch.no_grad()
def encode_graph(model, peptides, device, chunk=64):
    zs = []
    graphs = [graph(p) for p in peptides]
    for start in range(0, len(graphs), chunk):
        data = move_batch(batch(graphs[start:start + chunk]), device)
        zs.append(model.encode(data, sample=False)[0].cpu())
    return torch.cat(zs)


def latent_stats(z):
    """z: [N,64,16]. Dim 0 is shared length; dims 1-15 are content. PAD excluded."""
    mask = prefix(z)
    content = z[:, :, 1:][mask]
    lengths = mask.sum(1).float()
    x = content - content.mean(0, keepdim=True)
    cov = (x.T @ x) / max(len(x) - 1, 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(0).flip(0)
    total = eig.sum().clamp_min(1e-12)
    p = eig / total
    entropy = -(p * p.clamp_min(1e-12).log()).sum()
    std = content.std(0)
    active = int((std > 0.01 * std.max()).sum()) if len(std) else 0
    # peptide-level mean content vs length
    summed = (z[:, :, 1:] * mask[:, :, None]).sum(1)
    mean_content = summed / lengths[:, None].clamp_min(1)
    centered = mean_content - mean_content.mean(0)
    _, _, vh = torch.pca_lowrank(centered, q=min(8, centered.shape[1]))
    pc1 = centered @ vh[:, :1]
    length_pc1 = _corr(lengths, pc1[:, 0])
    content_norm = mean_content.norm(dim=1)
    return dict(
        n_peptides=int(z.shape[0]),
        n_sites=int(mask.sum()),
        content_std=[round(float(v), 6) for v in std],
        active_units_rel_1pct=active,
        eigenvalues=[round(float(v), 6) for v in eig],
        effective_rank=round(float(torch.exp(entropy)), 4),
        top3_variance_fraction=round(float(eig[:3].sum() / total), 4),
        length_pc1_corr=round(float(length_pc1), 4),
        length_norm_corr=round(float(_corr(lengths, content_norm)), 4),
        content_std_mean=round(float(std.mean()), 6),
    )


def _corr(a, b):
    a = a.float()
    b = b.float()
    a = a - a.mean()
    b = b - b.mean()
    denom = a.norm() * b.norm()
    if float(denom) == 0:
        return torch.tensor(0.0)
    return (a * b).sum() / denom


def load_rep(path, device):
    sys.path.insert(0, str(ROOT / "representation" / "rep004" / "src"))
    from m1_peptide.model import MonotonicModifiedPeptideAutoencoder
    from train_budget_rep004 import peptide_batch
    from m1_peptide.dataset import load_vocab

    state = torch.load(path, map_location=device, weights_only=True)
    cfg = dict(state["model_config"])
    cfg.pop("length_parameterization", None)
    model = MonotonicModifiedPeptideAutoencoder(**cfg).to(device).eval()
    model.load_state_dict(state["state_dict"])
    vocab_dir = ROOT / "data/peptides/vocab"
    vocabs = {k: load_vocab(vocab_dir, f"{name}.json") for k, name in [
        ("aa", "aa_vocab"), ("mod", "mod_vocab"), ("stereo", "stereo_vocab"),
        ("n", "n_term_vocab"), ("c", "c_term_vocab"),
    ]}
    return model, vocabs, peptide_batch


@torch.no_grad()
def encode_rep(model, peptides, vocabs, peptide_batch, device, chunk=64):
    zs = []
    for start in range(0, len(peptides), chunk):
        batch_in = peptide_batch(peptides[start:start + chunk], vocabs, device)
        zs.append(model.encode(batch_in).cpu())
    return torch.cat(zs)


@torch.no_grad()
def whole_flags(model, peptides, device):
    flags = []
    graphs = [graph(p) for p in peptides]
    for start in range(0, len(peptides), 64):
        data = move_batch(batch(graphs[start:start + 64]), device)
        z = model.encode(data, sample=False)[0]
        pred = model.predict(z)
        flags.extend(p == q for p, q in zip(pred, peptides[start:start + 64]))
    return flags


def main():
    device = resolve_device("cuda" if torch.cuda.is_available() else "cpu")
    records, _ = read_records()
    print("chemistry", flush=True)
    chem = chemistry_audit(records)
    status = {(r["split"], r["id"]): r for r in chem["rows"]}
    chem_public = {k: v for k, v in chem.items() if k != "rows"}

    peptides = {
        key: [p for _, p in records[key]]
        for key in ("source_val", "target_val")
    }
    ids = {
        key: [pid for pid, _ in records[key]]
        for key in ("source_val", "target_val")
    }
    target = peptides["target_val"]
    target_ids = ids["target_val"]

    print("latent", flush=True)
    latent = {}
    variants = ["mean_both", "attention_both", "attention_atom", "attention_residue"]
    for seed in (17, 18, 19):
        latent[f"seed{seed}"] = {}
        for name in variants:
            model = load_graph(RUNS / f"graph_ae_seed{seed}" / f"{name}.pt", device)
            parts = []
            for key in ("source_val", "target_val"):
                z = encode_graph(model, peptides[key], device)
                parts.append(latent_stats(z))
            both = torch.cat([
                encode_graph(model, peptides["source_val"], device),
                encode_graph(model, peptides["target_val"], device),
            ])
            latent[f"seed{seed}"][name] = dict(
                source_val=parts[0], target_val=parts[1], pooled=latent_stats(both)
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print("rep latent", flush=True)
    rep_latent = {}
    for seed in (17, 18, 19):
        model, vocabs, peptide_batch = load_rep(RUNS / f"encoder_seed{seed}" / "rep004_budget.pt", device)
        zs = [encode_rep(model, peptides[k], vocabs, peptide_batch, device) for k in ("source_val", "target_val")]
        rep_latent[f"seed{seed}"] = dict(
            source_val=latent_stats(zs[0]),
            target_val=latent_stats(zs[1]),
            pooled=latent_stats(torch.cat(zs)),
        )
        del model

    print("mask disagreements", flush=True)
    mask_rows = {}
    strict_of_target = [status[("target_val", pid)]["strict"] for pid in target_ids]
    for seed in (17, 18, 19):
        both = load_graph(RUNS / f"mask_seed{seed}" / "mean_both.pt", device)
        atom = load_graph(RUNS / f"mask_seed{seed}" / "mean_atom.pt", device)
        residue = load_graph(RUNS / f"mask_seed{seed}" / "mean_residue.pt", device)
        fb, fa, fr = whole_flags(both, target, device), whole_flags(atom, target, device), whole_flags(residue, target, device)
        both_not_atom = [target_ids[i] for i, (b, a) in enumerate(zip(fb, fa)) if b and not a]
        atom_not_both = [target_ids[i] for i, (b, a) in enumerate(zip(fb, fa)) if a and not b]
        # reconstruction vs strict sanitize on unmasked AE mean_both
        ae = load_graph(RUNS / f"graph_ae_seed{seed}" / "mean_both.pt", device)
        fae = whole_flags(ae, target, device)
        groups = {"strict_pass": [], "strict_fail": []}
        for ok, strict in zip(fae, strict_of_target):
            groups["strict_pass" if strict else "strict_fail"].append(ok)
        mask_rows[f"seed{seed}"] = dict(
            both_whole=sum(fb) / len(fb),
            atom_whole=sum(fa) / len(fa),
            residue_whole=sum(fr) / len(fr),
            both_only=len(both_not_atom),
            atom_only=len(atom_not_both),
            both_only_ids=both_not_atom[:30],
            ae_mean_by_sanitize={
                key: dict(n=len(vals), whole=sum(vals) / len(vals) if vals else None)
                for key, vals in groups.items()
            },
            probe=json.loads((RUNS / f"mask_seed{seed}" / "report.json").read_text())["results"]["mean_both"]["final_rec_kl"],
            probe_atom=json.loads((RUNS / f"mask_seed{seed}" / "report.json").read_text())["results"]["mean_atom"]["final_rec_kl"],
        )
        del both, atom, residue, ae

    # training probe from AE reports
    probes = {}
    for seed in (17, 18, 19):
        report = json.loads((RUNS / f"graph_ae_seed{seed}" / "report.json").read_text())
        probes[f"seed{seed}"] = {
            name: dict(initial=entry["initial_rec_kl"], final=entry["final_rec_kl"])
            for name, entry in report["results"].items()
        }

    summary = dict(
        device=str(device),
        chemistry=chem_public,
        latent_graph=latent,
        latent_rep004=rep_latent,
        mask_disagreement=mask_rows,
        ae_probes=probes,
        notes=[
            "Active units count content dimensions whose std exceeds 1% of the maximum std.",
            "Effective rank uses the covariance spectrum of non-PAD content coordinates.",
            "Length correlations use peptide-level mean content, not PAD positions.",
            "Strict sanitize failure is dominated by aromatic kekulization of the template, not atom-count mismatch.",
        ],
    )
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
