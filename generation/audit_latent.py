"""Load the retained REP-004 encoder and encode peptide records."""
from __future__ import annotations

import sys

import torch

from graphs import ROOT

HERE = ROOT / "generation"


def load_rep(path, device):
    sys.path.insert(0, str(ROOT / "representation" / "rep004" / "src"))
    sys.path.insert(0, str(HERE))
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
