"""Score generated peptides from sequence vectors with common AMP predictors."""
from __future__ import annotations

import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from app.property_models import property_model_status, score_property_models
from app.sequence_vector import AA, to_sequence_vector

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
GENERATION = PROJECT / "generation"
PREDICTION = PROJECT / "prediction"
VENDOR = PREDICTION / "results" / "plugin_eval" / "vendor"
MIC_HC50 = PROJECT / "models"
PREDICTOR_OPT = PREDICTION / "results" / "predictor_optimization"
AA_SET = set(AA)
DEVICE = torch.device("cpu")


def _round(value, digits=3):
    if value is None:
        return None
    return round(float(value), digits)


class PredictorHub:
    def __init__(self):
        self._amp_read = None
        self._apex = None
        self._witten = None
        self._hc50_rf = None
        self._mic_hc50 = {}
        self.errors = {}

    def score_records(self, records):
        vectors = [to_sequence_vector(record) for record in records]
        sequences = [item["sequence"] for item in vectors]
        physchem = [item["physchem"] for item in vectors]
        scores = {
            "mic_log10": self._safe("mic", lambda: self.score_mic_hc50(sequences, "ecoli_mic")),
            "hc50_log10": self._safe("hc50", lambda: self.score_mic_hc50(sequences, "hc50")),
        }
        extra = self._safe("property_models", lambda: score_property_models(sequences))
        rows = []
        for i, vector in enumerate(vectors):
            pred = dict(physchem[i])
            for key, values in scores.items():
                pred[key] = None if values is None else _round(values[i])
            if extra is not None:
                item = extra[i]
                for key, value in item.items():
                    pred[key] = value if key.endswith("_label") else _round(value)
            rows.append(
                dict(
                    vector=dict(
                        sequence=vector["sequence"],
                        token_ids=vector["token_ids"],
                        amino_acid_composition=vector["amino_acid_composition"],
                        input=vector["input"],
                        note=vector["note"],
                    ),
                    predictions=pred,
                    models=self.model_status(),
                )
            )
        return rows

    def model_status(self):
        names = [
            "physchem",
            "mic",
            "hc50",
            "property_models",
        ]
        status = {}
        for name in names:
            if name in self.errors:
                status[name] = dict(ok=False, error=self.errors[name])
            else:
                status[name] = dict(ok=True)
        if "property_models" not in self.errors:
            try:
                status["property_models"] = dict(ok=True, tasks=property_model_status())
            except Exception as exc:
                status["property_models"] = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
        status["display"] = dict(
            mic="mic",
            hc50="hc50",
            note="MIC 与 HC50 只保留验证集上更好的序列模型。",
        )
        return status

    def _safe(self, name, fn):
        try:
            values = fn()
            self.errors.pop(name, None)
            return values
        except Exception as exc:
            self.errors[name] = f"{type(exc).__name__}: {exc}"
            return None

    def score_apex(self, sequences):
        if self._apex is None:
            apex_dir = VENDOR / "apex"
            sys.path.insert(0, str(apex_dir))
            from utils import make_vocab, onehot_encoding

            word2idx, _ = make_vocab()
            models = []
            for path in sorted((apex_dir / "APEX_pathogen_models").glob("APEX_*")):
                model = torch.load(path, map_location="cpu", weights_only=False)
                model.eval()
                models.append(model)
            self._apex = dict(models=models, word2idx=word2idx, encode=onehot_encoding)
        preds = []
        ecoli_idx = [1, 2, 3]
        with torch.no_grad():
            for seq in sequences:
                if len(seq) > 50 or not set(seq) <= AA_SET:
                    preds.append(None)
                    continue
                encoded = self._apex["encode"]([seq], 52, self._apex["word2idx"])
                x = torch.LongTensor(encoded)
                ensemble = []
                for model in self._apex["models"]:
                    out = model(x).detach().numpy()[0]
                    mic = 10 ** (6 - out)
                    ensemble.append(mic[ecoli_idx].mean())
                preds.append(float(np.log10(np.mean(ensemble))))
        return preds

    def score_amp_read(self, sequences):
        if self._amp_read is None:
            amp_dir = VENDOR / "amp_read"
            sys.path.insert(0, str(amp_dir))
            import otherModelsRegression  # noqa: F401

            source = (amp_dir / "AMP_regression.py").read_text()
            source = source.replace("from Bio import SeqIO\n", "")
            start = source.index("def dataProcessPipeline")
            cut = source.index("trainData = TrainDataset")
            namespace = {
                "torch": torch,
                "np": np,
                "nn": torch.nn,
                "math": __import__("math"),
                "Dataset": torch.utils.data.Dataset,
                "mydict": {aa: i for i, aa in enumerate(AA)},
            }
            exec(compile(source[start:cut], "AMP_regression.py", "exec"), namespace)
            import __main__

            __main__.AttentionNetwork = namespace["AttentionNetwork"]
            __main__.PositionalEncoding = namespace["PositionalEncoding"]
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
            self._amp_read = dict(module=namespace, models=models, weights=weights)
        preds = []
        with torch.no_grad():
            for seq in sequences:
                if len(seq) > 100 or not set(seq) <= AA_SET:
                    preds.append(None)
                    continue
                x, mask = self._amp_read["module"]["dataProcessPipeline"](seq)
                x = x.unsqueeze(0).float()
                mask = mask.unsqueeze(0).float()
                values = []
                for name, model in self._amp_read["models"].items():
                    out = model(x, mask) if name == "Attention" else model(x)
                    values.append(float(torch.squeeze(out).item()) * self._amp_read["weights"][name])
                preds.append(sum(values))
        return preds

    def score_witten(self, sequences):
        if self._witten is None:
            sys.path.insert(0, str(PREDICTION))
            from eval_literature_predictors import WittenCNN, witten_tensor

            model = WittenCNN()
            model.load_state_dict(torch.load(PREDICTOR_OPT / "ecoli_mic_witten.pt", map_location="cpu", weights_only=True))
            model.eval()
            self._witten = dict(model=model, tensor=witten_tensor)
        preds = []
        with torch.no_grad():
            for seq in sequences:
                x = torch.tensor(self._witten["tensor"](seq)).unsqueeze(0)
                preds.append(float(self._witten["model"](x).item()))
        return preds

    def score_hc50_rf(self, sequences):
        if self._hc50_rf is None:
            sys.path.insert(0, str(PREDICTION))
            from eval_literature_predictors import composition

            model = pickle.loads((PREDICTOR_OPT / "hc50_composition_rf.pkl").read_bytes())
            self._hc50_rf = dict(model=model, composition=composition)
        feats = np.stack([self._hc50_rf["composition"](seq) for seq in sequences])
        return [float(x) for x in self._hc50_rf["model"].predict(feats)]

    def score_hemopi2(self, sequences):
        model_dir = VENDOR / "hemopi2_model" / "hemopi2"
        usable = []
        index = []
        for i, seq in enumerate(sequences):
            if len(seq) >= 6 and set(seq) <= AA_SET:
                usable.append(seq[:40])
                index.append(i)
        preds = [None] * len(sequences)
        if not usable:
            return preds
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            seq_file = work / "query.seq"
            feat_file = work / "features.csv"
            pred_file = work / "raw_pred.npy"
            seq_file.write_text("\n".join(usable) + "\n")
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
            helper = work / "predict_hemopi2.py"
            helper.write_text(
                "import pickle, sys\n"
                "import numpy as np, pandas as pd\n"
                "feats = pd.read_csv(sys.argv[1])\n"
                "clf = pickle.load(open(sys.argv[2], 'rb'))\n"
                "np.save(sys.argv[3], clf.predict(feats))\n"
            )
            python = Path(sys.executable)
            subprocess.check_call(
                [str(python), str(helper), str(feat_file), str(model_dir / "Model" / "HemoPI2_reg.sav"), str(pred_file)]
            )
            raw = np.load(pred_file)
            hc50 = np.exp(-raw)
            log_hc50 = np.log10(np.clip(hc50, 1e-8, None))
            for i, value in zip(index, log_hc50):
                preds[i] = float(value)
        return preds

    def score_mic_hc50(self, sequences, task):
        if task not in self._mic_hc50:
            sys.path.insert(0, str(PREDICTION))
            import esm
            from train_mic_hc50 import FineTuneModel, PeptideSet, collate

            backbone, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
            model = FineTuneModel(backbone, False)
            weight = MIC_HC50 / f"{task}_sequence_finetune.pt"
            state = torch.load(weight, map_location="cpu", weights_only=False)
            model.load_state_dict(state)
            model.eval()
            self._mic_hc50[task] = dict(model=model, alphabet=alphabet, PeptideSet=PeptideSet, collate=collate)
        pack = self._mic_hc50[task]
        rows = [dict(sequence=seq, amidated="0", acetylated="0", has_d="0", d_fraction="0", y="0") for seq in sequences]
        loader = torch.utils.data.DataLoader(
            pack["PeptideSet"](rows, False),
            batch_size=4,
            shuffle=False,
            collate_fn=lambda batch: pack["collate"](batch, pack["alphabet"]),
        )
        preds = []
        with torch.no_grad():
            for tokens, mods, _ in loader:
                out = pack["model"](tokens, pack["alphabet"], mods).cpu().numpy()
                preds.extend(float(x) for x in out)
        return preds


HUB = PredictorHub()


def score_records(records):
    return HUB.score_records(records)
