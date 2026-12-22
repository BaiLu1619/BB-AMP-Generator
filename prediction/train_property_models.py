"""Train AMP property models on sequence vectors and PLM embeddings.

Selection uses validation only. MIC/HC50 test rows are not loaded.
"""
from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
from app.sequence_vector import AA, to_sequence_vector  # noqa: E402

AA_SET = set(AA)
OUT = HERE / "results" / "classifiers"
DATA = OUT / "data"
AMP_XLSX = Path("/home/pengshiyu/AMP_Project_Data_16633186/AMPSorter&BioToxiPept dataset.xlsx")
SOL_DIR = Path(
    "/home/pengshiyu/BB_AMP/data/raw/user_archive_complete_v1/抗菌肽课题数据/"
    "03_属性表征与证据数据/03_溶解性二分类_PepLand_PeptideBERT"
)
HC50_SPLIT = HERE / "results" / "mic_hc50" / "hc50_split.csv"
SEED = 17
ESM_LAYER = 6


def clean_seq(value) -> str | None:
    seq = "".join(str(value).split()).upper()
    if not seq or not set(seq) <= AA_SET:
        return None
    return seq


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


def load_esm():
    import esm

    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model.eval()
    return model, alphabet


def embed_sequences(sequences, cache_path: Path):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached = {}
    if cache_path.exists():
        pack = np.load(cache_path, allow_pickle=True)
        cached = {str(k): v for k, v in zip(pack["sequences"], pack["embeddings"])}
    missing = [seq for seq in dict.fromkeys(sequences) if seq not in cached]
    if missing:
        model, alphabet = load_esm()
        converter = alphabet.get_batch_converter()
        with torch.no_grad():
            for start in range(0, len(missing), 32):
                batch = missing[start : start + 32]
                _, _, tokens = converter([(str(i), seq[:1022]) for i, seq in enumerate(batch)])
                reprs = model(tokens, repr_layers=[ESM_LAYER])["representations"][ESM_LAYER]
                for i, seq in enumerate(batch):
                    cached[seq] = reprs[i, 1 : len(seq) + 1].mean(0).cpu().numpy().astype(np.float32)
        keys = np.array(list(cached), dtype=object)
        vals = np.stack([cached[k] for k in keys])
        np.savez_compressed(cache_path, sequences=keys, embeddings=vals)
    return np.stack([cached[seq] for seq in sequences])


def clf_metrics(y_true, prob):
    pred = (prob >= 0.5).astype(int)
    out = dict(n=int(len(y_true)), accuracy=float(accuracy_score(y_true, pred)))
    if len(set(y_true)) == 2:
        out["auroc"] = float(roc_auc_score(y_true, prob))
    else:
        out["auroc"] = None
    return out


def reg_metrics(y_true, pred):
    rho = spearmanr(y_true, pred).correlation
    return dict(
        n=int(len(y_true)),
        mae=float(mean_absolute_error(y_true, pred)),
        spearman=None if rho is None or np.isnan(rho) else float(rho),
    )


def better_clf(a, b):
    a_auc = -1 if a["auroc"] is None else a["auroc"]
    b_auc = -1 if b["auroc"] is None else b["auroc"]
    if b_auc > a_auc + 1e-12:
        return True
    if abs(b_auc - a_auc) <= 1e-12 and b["accuracy"] > a["accuracy"]:
        return True
    return False


def better_reg(a, b):
    a_rho = -1 if a["spearman"] is None else a["spearman"]
    b_rho = -1 if b["spearman"] is None else b["spearman"]
    if b_rho > a_rho + 1e-12:
        return True
    if abs(b_rho - a_rho) <= 1e-12 and b["mae"] < a["mae"]:
        return True
    return False


def fit_xgb_clf(x, y):
    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=8,
        eval_metric="logloss",
        random_state=SEED,
        tree_method="hist",
    )
    model.fit(x, y)
    return model


def fit_rf_clf(x, y):
    model = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        n_jobs=8,
        random_state=SEED,
    )
    model.fit(x, y)
    return model


def fit_rf_reg(x, y):
    model = RandomForestRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        n_jobs=8,
        random_state=SEED,
    )
    model.fit(x, y)
    return model


def save_pickle(path: Path, obj):
    path.write_bytes(pickle.dumps(obj))


def load_amp():
    df = pd.read_excel(AMP_XLSX, sheet_name="AMP_data split")
    rows = {"train": [], "val": []}
    for seq, split in zip(df["Sequence"], df["Dataset"]):
        seq = clean_seq(seq)
        if seq is None or not (1 <= len(seq) <= 64):
            continue
        if str(split).startswith("tr-"):
            rows["train"].append((seq, 1 if str(split).endswith("AMP") and "Non" not in str(split) else 0))
        elif str(split).startswith("v-"):
            rows["val"].append((seq, 1 if str(split).endswith("AMP") and "Non" not in str(split) else 0))
    return rows


def load_toxin():
    df = pd.read_excel(AMP_XLSX, sheet_name="Toxin_data split")
    rows = {"train": [], "val": []}
    for seq, split, label in zip(df["Sequence"], df["Dataset"], df["Label"]):
        seq = clean_seq(seq)
        if seq is None or not (1 <= len(seq) <= 64):
            continue
        y = 1 if str(label) == "toxin" else 0
        if split == "train":
            rows["train"].append((seq, y))
        elif split == "valid":
            rows["val"].append((seq, y))
    return rows


def load_hemolysis():
    df = pd.read_csv(HC50_SPLIT)
    rows = {"train": [], "val": []}
    for rec in df.itertuples(index=False):
        if rec.split not in ("train", "val"):
            continue
        seq = clean_seq(rec.sequence)
        if seq is None:
            continue
        rows[rec.split].append((seq, 1 if float(rec.y) < 2.0 else 0))
    return rows


def load_solubility():
    frames = [
        pd.read_csv(SOL_DIR / "peptidebert_solubility.csv"),
        pd.read_csv(SOL_DIR / "pepland_solubility.csv"),
    ]
    labels = {}
    conflict = set()
    for df in frames:
        for seq, y in zip(df["sequence"], df["label"]):
            seq = clean_seq(seq)
            if seq is None or not (5 <= len(seq) <= 64):
                continue
            y = int(y)
            if seq in labels and labels[seq] != y:
                conflict.add(seq)
            else:
                labels[seq] = y
    for seq in conflict:
        labels.pop(seq, None)
    items = list(labels.items())
    train, val = train_test_split(items, test_size=0.2, random_state=SEED, stratify=[y for _, y in items])
    return {"train": train, "val": val, "n_conflict": len(conflict)}


def load_stability():
    path = next((DATA / "peplife2").rglob("peplife2.csv"))
    grouped = {}
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            seq = clean_seq(row.get("seq", ""))
            if seq is None or not (5 <= len(seq) <= 64):
                continue
            if not (
                row.get("nter") == "Free"
                and row.get("cter") == "Free"
                and row.get("lin_cyc") == "Linear"
                and row.get("chiral") == "L"
                and row.get("chem_mod") == "None"
            ):
                continue
            try:
                hl = float(row.get("hl"))
            except (TypeError, ValueError):
                continue
            if hl <= 0:
                continue
            grouped.setdefault(seq, []).append(np.log10(hl))
    items = [(seq, float(np.median(vals))) for seq, vals in grouped.items()]
    train, val = train_test_split(items, test_size=0.2, random_state=SEED)
    return {"train": train, "val": val}


def xy(pairs):
    seqs = [s for s, _ in pairs]
    y = np.asarray([v for _, v in pairs])
    return seqs, y


def train_classification(name, family, splits, embed_cache):
    train_seq, y_train = xy(splits["train"])
    val_seq, y_val = xy(splits["val"])
    x_train = composition_features(train_seq)
    x_val = composition_features(val_seq)
    fit = fit_xgb_clf if family == "xgboost" else fit_rf_clf
    family_model = fit(x_train, y_train)
    family_prob = family_model.predict_proba(x_val)[:, 1]
    family_metrics = clf_metrics(y_val, family_prob)

    z_train = embed_sequences(train_seq, embed_cache)
    z_val = embed_sequences(val_seq, embed_cache)
    plm_model = fit(z_train, y_train)
    plm_prob = plm_model.predict_proba(z_val)[:, 1]
    plm_metrics = clf_metrics(y_val, plm_prob)

    selected = "plm" if better_clf(family_metrics, plm_metrics) else family
    model = plm_model if selected == "plm" else family_model
    save_pickle(OUT / f"{name}_{selected}.pkl", model)
    return dict(
        task="classification",
        family=family,
        n_train=len(train_seq),
        n_val=len(val_seq),
        pos_train=float(np.mean(y_train)),
        pos_val=float(np.mean(y_val)),
        candidates={family: family_metrics, "plm": plm_metrics},
        selected=selected,
        selected_metrics=plm_metrics if selected == "plm" else family_metrics,
        weight=str(OUT / f"{name}_{selected}.pkl"),
    )


def train_regression(name, family, splits, embed_cache):
    train_seq, y_train = xy(splits["train"])
    val_seq, y_val = xy(splits["val"])
    x_train = composition_features(train_seq)
    x_val = composition_features(val_seq)
    family_model = fit_rf_reg(x_train, y_train)
    family_metrics = reg_metrics(y_val, family_model.predict(x_val))

    z_train = embed_sequences(train_seq, embed_cache)
    z_val = embed_sequences(val_seq, embed_cache)
    plm_model = fit_rf_reg(z_train, y_train)
    plm_metrics = reg_metrics(y_val, plm_model.predict(z_val))

    selected = "plm" if better_reg(family_metrics, plm_metrics) else family
    model = plm_model if selected == "plm" else family_model
    save_pickle(OUT / f"{name}_{selected}.pkl", model)
    return dict(
        task="regression",
        family=family,
        target="log10_half_life_seconds",
        n_train=len(train_seq),
        n_val=len(val_seq),
        candidates={family: family_metrics, "plm": plm_metrics},
        selected=selected,
        selected_metrics=plm_metrics if selected == "plm" else family_metrics,
        weight=str(OUT / f"{name}_{selected}.pkl"),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    embed_cache = OUT / "esm2_8m_embeddings.npz"
    amp = load_amp()
    toxin = load_toxin()
    hemo = load_hemolysis()
    sol = load_solubility()
    stab = load_stability()
    report = dict(
        protocol=dict(
            selection="validation only",
            mic_hc50_test_used=False,
            seed=SEED,
            sequence_vector="AAC-20 + length/charge/GRAVY/hydrophobic moment/Boman/aliphatic/aromatic",
            plm="frozen ESM-2 8M mean pool + same family head",
            hemolysis_label="HC50 train/val, hemolytic if HC50 < 100 uM (log10 < 2)",
            cytotoxicity_label="BioToxiPept toxin vs non-toxin",
            solubility_filter="standard AA, length 5-64, drop conflicting labels",
            stability_filter="PEPlife2 unmodified linear L peptides, median log10 half-life seconds",
        ),
        solubility_conflicts=sol["n_conflict"],
        tasks={},
    )
    report["tasks"]["antimicrobial"] = train_classification("antimicrobial", "xgboost", amp, embed_cache)
    report["tasks"]["hemolysis"] = train_classification("hemolysis", "xgboost", hemo, embed_cache)
    report["tasks"]["cytotoxicity"] = train_classification("cytotoxicity", "xgboost", toxin, embed_cache)
    report["tasks"]["solubility"] = train_classification("solubility", "rf", sol, embed_cache)
    report["tasks"]["stability"] = train_regression("stability", "rf", stab, embed_cache)
    report["display"] = dict(
        mic="sequence_finetune",
        mic_val_spearman=0.5653678863031986,
        hc50="sequence_finetune",
        hc50_val_spearman=0.45480744919257415,
        note="MIC/HC50 keep the better sequence-vector models from the locked validation comparison.",
    )
    (OUT / "selection.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
