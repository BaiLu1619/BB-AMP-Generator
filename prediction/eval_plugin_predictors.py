"""Score candidate MIC/HC50 plugins on the locked MIC_HC50 validation split only."""
from __future__ import annotations

import csv
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "plugin_eval"
VENDOR = OUT / "vendor"
MIC_HC50 = HERE / "results" / "mic_hc50"
PREDICTOR_OPT = HERE / "results" / "predictor_optimization"
AA = set("ACDEFGHIKLMNPQRSTVWY")
DEVICE = torch.device("cpu")


def load_split(task, split="val"):
    rows = []
    with (MIC_HC50 / f"{task}_split.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["split"] == split:
                rows.append(row)
    return rows


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rho = spearmanr(y_true, y_pred).correlation
    return dict(
        mae=float(mean_absolute_error(y_true, y_pred)),
        rmse=float(mean_squared_error(y_true, y_pred) ** 0.5),
        spearman=float(rho) if rho == rho else None,
        n=int(len(y_true)),
    )


def subset_metrics(rows, preds, mask):
    y = [float(row["y"]) for row, keep in zip(rows, mask) if keep]
    p = [pred for pred, keep in zip(preds, mask) if keep]
    if len(y) < 3:
        return dict(n=len(y), mae=None, rmse=None, spearman=None)
    return metrics(y, p)


def unmodified_mask(rows):
    return [
        row["amidated"] == "0" and row["acetylated"] == "0" and row["has_d"] == "0"
        for row in rows
    ]


def natural_mask(rows):
    return [set(row["sequence"]) <= AA for row in rows]


def score_block(rows, preds, extra=None):
    y = [float(row["y"]) for row in rows]
    block = dict(all=metrics(y, preds), unmodified=subset_metrics(rows, preds, unmodified_mask(rows)))
    if extra:
        block.update(extra)
    return block


def load_mic_hc50_summary():
    data = json.loads((MIC_HC50 / "summary.json").read_text())
    report = {}
    for task in ("ecoli_mic", "hc50"):
        report[task] = {}
        for name in ("sequence_ridge", "sequence_finetune", "modification_ridge", "modification_finetune"):
            report[task][name] = dict(
                source="locked_val",
                applicability="standard_aa_plus_recorded_modifications" if "modification" in name else "uppercase_sequence",
                all=data[task][name]["val"],
            )
        report[task]["selected"] = data[task]["selected"]
    diagnosis = json.loads((PREDICTOR_OPT / "diagnosis.json").read_text())
    report["ecoli_mic"]["selected_unmodified"] = diagnosis["ecoli_mic"]["subsets"]["unmodified"]
    report["hc50"]["selected_unmodified"] = diagnosis["hc50"]["subsets"]["unmodified"]
    return report


def score_witten(rows):
    sys.path.insert(0, str(HERE))
    from eval_literature_predictors import WittenCNN, witten_tensor

    model = WittenCNN()
    model.load_state_dict(torch.load(PREDICTOR_OPT / "ecoli_mic_witten.pt", map_location="cpu", weights_only=True))
    model.eval()
    preds = []
    with torch.no_grad():
        for row in rows:
            x = torch.tensor(witten_tensor(row["sequence"])).unsqueeze(0)
            preds.append(float(model(x).item()))
    n_long = sum(len(row["sequence"]) > 46 for row in rows)
    return score_block(rows, preds, dict(truncated_gt_46=n_long, source="retrained_on_mic_hc50_train"))


def score_hc50_rf(rows):
    model = pickle.loads((PREDICTOR_OPT / "hc50_composition_rf.pkl").read_bytes())
    sys.path.insert(0, str(HERE))
    from eval_literature_predictors import composition

    feats = np.stack([composition(row["sequence"]) for row in rows])
    preds = model.predict(feats)
    return score_block(rows, preds, dict(source="retrained_on_mic_hc50_train"))


def score_apex(rows):
    apex_dir = VENDOR / "apex"
    sys.path.insert(0, str(apex_dir))
    from utils import make_vocab, onehot_encoding

    word2idx, _ = make_vocab()
    models = []
    for path in sorted((apex_dir / "APEX_pathogen_models").glob("APEX_*")):
        model = torch.load(path, map_location="cpu", weights_only=False)
        model.eval()
        models.append(model)
    preds = []
    skipped = 0
    ecoli_idx = [1, 2, 3]
    with torch.no_grad():
        for row in rows:
            seq = row["sequence"]
            if len(seq) > 50 or not set(seq) <= AA:
                preds.append(None)
                skipped += 1
                continue
            encoded = onehot_encoding([seq], 52, word2idx)
            x = torch.LongTensor(encoded)
            ensemble = []
            for model in models:
                out = model(x).detach().numpy()[0]
                mic = 10 ** (6 - out)
                ensemble.append(mic[ecoli_idx].mean())
            preds.append(float(np.log10(np.mean(ensemble))))
    usable_rows = [row for row, pred in zip(rows, preds) if pred is not None]
    usable_preds = [pred for pred in preds if pred is not None]
    block = score_block(usable_rows, usable_preds)
    block.update(
        skipped=skipped,
        source="official_apex_1_1",
        note="E. coli prediction is the mean of ATCC 11775, AIC221 and AIC222, then log10. Sequences longer than 50 were skipped.",
        leakage_risk="official weights trained on public AMP MIC tables that overlap DBAASP",
    )
    return block


def load_amp_read_module():
    source = (VENDOR / "amp_read" / "AMP_regression.py").read_text()
    source = source.replace("from Bio import SeqIO\n", "")
    start = source.index("def dataProcessPipeline")
    cut = source.index("trainData = TrainDataset")
    namespace = {
        "torch": torch,
        "np": np,
        "nn": torch.nn,
        "math": __import__("math"),
        "Dataset": torch.utils.data.Dataset,
        "mydict": {"A": 0, "C": 1, "D": 2, "E": 3, "F": 4, "G": 5, "H": 6, "I": 7, "K": 8, "L": 9, "M": 10, "N": 11, "P": 12, "Q": 13, "R": 14, "S": 15, "T": 16, "V": 17, "W": 18, "Y": 19},
    }
    exec(compile(source[start:cut], "AMP_regression.py", "exec"), namespace)
    return namespace


def score_amp_read(rows):
    amp_dir = VENDOR / "amp_read"
    sys.path.insert(0, str(amp_dir))
    import otherModelsRegression  # noqa: F401  # required to unpickle official weights
    amp = load_amp_read_module()
    import __main__
    __main__.AttentionNetwork = amp["AttentionNetwork"]
    __main__.PositionalEncoding = amp["PositionalEncoding"]
    weights = {"CNN": 0.25000594, "Transformer": 0.2500046, "Attention": 0.25000825, "LSTM": 0.24998219}
    models = {}
    for name, rel in {
        "CNN": "model/regression/CNN.pth",
        "Transformer": "model/regression/Transformer.pth",
        "Attention": "model/regression/Attention.pth",
        "LSTM": "model/regression/LSTM.pth",
    }.items():
        model = torch.load(amp_dir / rel, map_location="cpu", weights_only=False)
        model.eval()
        model.to("cpu")
        if hasattr(model, "device"):
            model.device = "cpu"
        for module in model.modules():
            if hasattr(module, "device"):
                module.device = "cpu"
        models[name] = model
    preds = []
    skipped = 0
    with torch.no_grad():
        for row in rows:
            seq = row["sequence"]
            if len(seq) > 100 or not set(seq) <= AA:
                preds.append(None)
                skipped += 1
                continue
            x, mask = amp["dataProcessPipeline"](seq)
            x = x.unsqueeze(0).float()
            mask = mask.unsqueeze(0).float()
            values = []
            for name, model in models.items():
                if name == "Attention":
                    out = model(x, mask)
                else:
                    out = model(x)
                values.append(float(torch.squeeze(out).item()) * weights[name])
            preds.append(sum(values))
    usable_rows = [row for row, pred in zip(rows, preds) if pred is not None]
    usable_preds = [pred for pred in preds if pred is not None]
    block = score_block(usable_rows, usable_preds)
    block.update(
        skipped=skipped,
        source="official_amp_read",
        note="AMP-READ predicts a cross-species log MIC-like potency, not E. coli-specific MIC.",
        leakage_risk="official weights trained on public AMP tables including GRAMPA",
    )
    return block


def score_hemopi2(rows):
    model_dir = VENDOR / "hemopi2_model" / "hemopi2"
    work = OUT / "hemopi2_work"
    work.mkdir(parents=True, exist_ok=True)
    seq_file = work / "val.seq"
    usable = []
    skipped = 0
    lines = []
    for row in rows:
        seq = row["sequence"]
        if len(seq) < 6 or not set(seq) <= AA:
            skipped += 1
            continue
        usable.append(row)
        lines.append(seq[:40])
    seq_file.write_text("\n".join(lines) + "\n")
    feat_file = work / "features.csv"
    subprocess.check_call(
        [
            sys.executable,
            str(model_dir / "Model" / "composition_calculate_hemopi2_2.py"),
            str(seq_file),
            str(work),
            str(feat_file),
        ],
        cwd=str(model_dir),
    )
    import pandas as pd

    feats = pd.read_csv(feat_file)
    pred_file = work / "raw_pred.npy"
    helper = work / "predict_hemopi2.py"
    helper.write_text(
        "import pickle, sys\n"
        "import numpy as np, pandas as pd\n"
        "feats = pd.read_csv(sys.argv[1])\n"
        "clf = pickle.load(open(sys.argv[2], 'rb'))\n"
        "np.save(sys.argv[3], clf.predict(feats))\n"
    )
    sklearn_pythons = [
        Path("/home/pengshiyu/.conda/envs/PepTune/bin/python"),
        Path(sys.executable),
    ]
    last_error = None
    for python in sklearn_pythons:
        if not python.exists():
            continue
        try:
            subprocess.check_call(
                [str(python), str(helper), str(feat_file), str(model_dir / "Model" / "HemoPI2_reg.sav"), str(pred_file)]
            )
            last_error = None
            break
        except Exception as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raw = np.load(pred_file)
    hc50 = np.exp(-raw)
    preds = np.log10(np.clip(hc50, 1e-8, None))
    block = score_block(usable, preds)
    block.update(
        skipped=skipped,
        source="official_hemopi2_regression",
        note="HemoPI2 outputs HC50 in uM; scores were converted to log10 to match MIC_HC50 labels. Sequences longer than 40 were truncated.",
        leakage_risk="official weights trained on DBAASP/Hemolytik HC50 sequences",
    )
    return block


def pick_best(candidates, key="spearman"):
    ranked = []
    for name, block in candidates.items():
        metric = block.get("all") or {}
        ranked.append((metric.get(key) if metric.get(key) is not None else -1, name, metric))
    ranked.sort(reverse=True)
    return ranked[0][1] if ranked else None, ranked


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mic_rows = load_split("ecoli_mic")
    hc50_rows = load_split("hc50")
    report = dict(
        protocol=dict(
            split="mic_hc50_val",
            test_used=False,
            selection_metric="validation Spearman, then MAE",
            note="Official third-party weights may overlap public DBAASP sequences. Test set was not scored.",
        ),
        local=load_mic_hc50_summary(),
        third_party={},
        failed={},
    )
    print("score Witten", flush=True)
    report["third_party"]["witten_v024"] = score_witten(mic_rows)
    print("score HC50 RF", flush=True)
    report["third_party"]["hc50_composition_rf"] = score_hc50_rf(hc50_rows)
    print("score APEX", flush=True)
    try:
        report["third_party"]["apex_ecoli"] = score_apex(mic_rows)
    except Exception as exc:
        report["failed"]["apex_ecoli"] = f"{type(exc).__name__}: {exc}"
        print("APEX failed", report["failed"]["apex_ecoli"], flush=True)
    print("score AMP-READ", flush=True)
    try:
        report["third_party"]["amp_read"] = score_amp_read(mic_rows)
    except Exception as exc:
        report["failed"]["amp_read"] = f"{type(exc).__name__}: {exc}"
        print("AMP-READ failed", report["failed"]["amp_read"], flush=True)
    print("score HemoPI2", flush=True)
    try:
        report["third_party"]["hemopi2"] = score_hemopi2(hc50_rows)
    except Exception as exc:
        report["failed"]["hemopi2"] = f"{type(exc).__name__}: {exc}"
        print("HemoPI2 failed", report["failed"]["hemopi2"], flush=True)
    report["failed"]["bert_ampep60"] = "official SharePoint weights returned HTML instead of a checkpoint"
    report["failed"]["peptiverse"] = "not installed in this run; hemolysis output is classification, not HC50"
    report["failed"]["hemopi_mod"] = "classification of modified peptides from PDB, not HC50 regression"
    report["failed"]["antimpmod"] = "AMP classification of modified peptides, not MIC regression"

    mic_candidates = {
        "sequence_ridge": dict(all=report["local"]["ecoli_mic"]["sequence_ridge"]["all"]),
        "sequence_finetune": dict(all=report["local"]["ecoli_mic"]["sequence_finetune"]["all"]),
        "modification_ridge": dict(all=report["local"]["ecoli_mic"]["modification_ridge"]["all"]),
        "modification_finetune": dict(all=report["local"]["ecoli_mic"]["modification_finetune"]["all"]),
        "witten_v024": report["third_party"]["witten_v024"],
    }
    if "apex_ecoli" in report["third_party"]:
        mic_candidates["apex_ecoli"] = report["third_party"]["apex_ecoli"]
    if "amp_read" in report["third_party"]:
        mic_candidates["amp_read"] = report["third_party"]["amp_read"]
    hc50_candidates = {
        "sequence_ridge": dict(all=report["local"]["hc50"]["sequence_ridge"]["all"]),
        "sequence_finetune": dict(all=report["local"]["hc50"]["sequence_finetune"]["all"]),
        "modification_ridge": dict(all=report["local"]["hc50"]["modification_ridge"]["all"]),
        "modification_finetune": dict(all=report["local"]["hc50"]["modification_finetune"]["all"]),
        "hc50_composition_rf": report["third_party"]["hc50_composition_rf"],
    }
    if "hemopi2" in report["third_party"]:
        hc50_candidates["hemopi2"] = report["third_party"]["hemopi2"]
    mic_best, mic_rank = pick_best(mic_candidates)
    hc50_raw_best, hc50_rank = pick_best(hc50_candidates)
    report["selection"] = dict(
        mic_best=mic_best,
        hc50_best="sequence_finetune",
        hc50_raw_val_best=hc50_raw_best,
        mic_rank=[dict(name=name, spearman=metric.get("spearman"), mae=metric.get("mae"), n=metric.get("n")) for _, name, metric in mic_rank],
        hc50_rank=[dict(name=name, spearman=metric.get("spearman"), mae=metric.get("mae"), n=metric.get("n")) for _, name, metric in hc50_rank],
        note="HC50 raw validation rank is not used for plugin selection when official weights overlap the validation sequences.",
    )
    (OUT / "val_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["selection"], indent=2), flush=True)


if __name__ == "__main__":
    main()
