"""Load selected AMP property models and score sequence vectors."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from app.sequence_vector import to_sequence_vector

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
MODEL_DIR = PROJECT / "models" / "classifiers"
SELECTION = MODEL_DIR / "selection.json"
ESM_LAYER = 6


def composition_features(sequences):
    rows = []
    for seq in sequences:
        vec = to_sequence_vector(seq)
        phys = vec["physchem"]
        rows.append(
            vec["amino_acid_composition"]
            + [
                phys["length"],
                phys["net_charge"],
                phys["gravy"],
                phys["hydrophobic_moment"],
                phys["boman_index"],
                phys["aliphatic_index"],
                phys["aromatic_fraction"],
            ]
        )
    return np.asarray(rows, dtype=np.float32)


class PropertyModels:
    def __init__(self):
        self.selection = json.loads(SELECTION.read_text()) if SELECTION.exists() else {}
        self.models = {}
        self._esm = None

    def _load(self, task):
        if task not in self.models:
            selected = self.selection["tasks"][task]["selected"]
            path = MODEL_DIR / f"{task}_{selected}.pkl"
            self.models[task] = dict(kind=selected, model=pickle.loads(path.read_bytes()))
        return self.models[task]

    def _esm_embed(self, sequences):
        if self._esm is None:
            import esm

            model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
            model.eval()
            self._esm = dict(model=model, alphabet=alphabet, converter=alphabet.get_batch_converter())
        pack = self._esm
        embeddings = []
        with torch.no_grad():
            for start in range(0, len(sequences), 16):
                batch = sequences[start : start + 16]
                _, _, tokens = pack["converter"]([(str(i), seq[:1022]) for i, seq in enumerate(batch)])
                reprs = pack["model"](tokens, repr_layers=[ESM_LAYER])["representations"][ESM_LAYER]
                for i, seq in enumerate(batch):
                    embeddings.append(reprs[i, 1 : len(seq) + 1].mean(0).cpu().numpy())
        return np.stack(embeddings).astype(np.float32)

    def _features(self, task, sequences):
        pack = self._load(task)
        if pack["kind"] == "plm":
            return pack, self._esm_embed(sequences)
        return pack, composition_features(sequences)

    def score(self, sequences):
        rows = [dict() for _ in sequences]
        usable = [(i, seq) for i, seq in enumerate(sequences) if seq]
        if not usable:
            return rows
        index = [i for i, _ in usable]
        seqs = [seq for _, seq in usable]

        for task, key in (
            ("antimicrobial", "antimicrobial_prob"),
            ("hemolysis", "hemolysis_prob"),
            ("cytotoxicity", "cytotoxicity_prob"),
            ("solubility", "solubility_prob"),
        ):
            pack, feats = self._features(task, seqs)
            prob = pack["model"].predict_proba(feats)[:, 1]
            for i, value in zip(index, prob):
                rows[i][key] = float(value)
                rows[i][key.replace("_prob", "_label")] = int(value >= 0.5)

        pack, feats = self._features("stability", seqs)
        pred = pack["model"].predict(feats)
        for i, value in zip(index, pred):
            seconds = float(10 ** float(value))
            rows[i]["stability_half_life_hours"] = seconds / 3600.0
            rows[i]["stability_log10_seconds"] = float(value)
        return rows

    def status(self):
        tasks = self.selection.get("tasks", {})
        return {
            task: dict(ok=True, selected=info.get("selected"), metrics=info.get("selected_metrics"))
            for task, info in tasks.items()
        }


MODELS = None


def score_property_models(sequences):
    global MODELS
    if MODELS is None:
        MODELS = PropertyModels()
    return MODELS.score(sequences)


def property_model_status():
    global MODELS
    if MODELS is None:
        MODELS = PropertyModels()
    return MODELS.status()
