"""Decode retained REP-004 latents and keep the frozen evaluation step count."""
from __future__ import annotations

from graphs import AA, CAP, Peptide

EVAL_STEPS = 32
BASE_STEPS = 2000
BRANCH_STEPS = 1000
BB_WEIGHT = 0.2
BB_MATCH_DROP_MAX = 0.02
BB_ACCEPT_DROP_MAX = 0.02


def rep_predict(model, z, vocabs):
    inverse_aa = {i: name for name, i in vocabs["aa"].items()}
    inverse_n = {i: name for name, i in vocabs["n"].items()}
    inverse_c = {i: name for name, i in vocabs["c"].items()}
    d_id = vocabs["stereo"]["D"]
    decoded = model.decode(z)
    presence = decoded["presence_logits"].argmax(-1)
    amino = decoded["aa_logits"].argmax(-1)
    stereo = decoded["stereo_logits"].argmax(-1)
    n_hat = decoded["n_term_logits"].argmax(-1)
    c_hat = decoded["c_term_logits"].argmax(-1)
    peptides = []
    for row in range(len(z)):
        length = int(presence[row].sum())
        try:
            seq = "".join(inverse_aa[int(i)] for i in amino[row, :length].tolist())
            if set(seq) - set(AA):
                peptides.append(None)
                continue
            sites = tuple(i for i in range(length) if int(stereo[row, i]) == d_id)
            n_name = inverse_n[int(n_hat[row])]
            c_name = inverse_c[int(c_hat[row])]
            peptides.append(Peptide(seq, sites, CAP.index(n_name), int(c_name == "AMIDATION")))
        except (KeyError, ValueError):
            peptides.append(None)
    return peptides


def batched_predict(predict, z, chunk=64):
    out = []
    for start in range(0, len(z), chunk):
        out.extend(predict(z[start:start + chunk]))
    return out


class PredictAdapter:
    """flow.evaluate calls vae.predict."""

    def __init__(self, predict):
        self.predict = predict
