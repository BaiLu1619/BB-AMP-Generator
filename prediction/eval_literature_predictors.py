"""Literature MIC and HC50 models retrained on the locked split. Selection uses validation only."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertModel, BertTokenizer

from train_mic_hc50 import better, load_rows, metrics

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "predictor_optimization"
AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: i for i, aa in enumerate(AA)}
WITTEN_MAX_LEN = 46
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SELECTED_VAL = {
    "ecoli_mic": dict(mae=0.5502544045448303, spearman=0.5774019566896221),
    "hc50": dict(mae=0.46623706817626953, spearman=0.45480744919257415),
}


def composition(sequence):
    seq = sequence.upper()
    aac = np.zeros(20, dtype=float)
    dpc = np.zeros(400, dtype=float)
    for ch in seq:
        if ch in AA_INDEX:
            aac[AA_INDEX[ch]] += 1
    if seq:
        aac /= len(seq)
    if len(seq) > 1:
        for a, b in zip(seq, seq[1:]):
            if a in AA_INDEX and b in AA_INDEX:
                dpc[AA_INDEX[a] * 20 + AA_INDEX[b]] += 1
        dpc /= len(seq) - 1
    extra = np.array(
        [
            len(seq),
            sum(ch in "KRH" for ch in seq) / max(len(seq), 1),
            sum(ch in "AILMFWV" for ch in seq) / max(len(seq), 1),
        ],
        dtype=float,
    )
    return np.concatenate((aac, dpc, extra))


class WittenCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConstantPad1d((5, 5), 0.0),
            nn.Conv1d(21, 64, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool1d(2, 2),
            nn.Conv1d(64, 64, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(64 * 11, 100),
            nn.ReLU(),
            nn.Linear(100, 20),
            nn.ReLU(),
            nn.Linear(20, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def witten_tensor(sequence):
    x = np.zeros((21, WITTEN_MAX_LEN), dtype=np.float32)
    for i, ch in enumerate(sequence[:WITTEN_MAX_LEN]):
        if ch in AA_INDEX:
            x[AA_INDEX[ch], i] = 1.0
        else:
            x[20, i] = 1.0
    return x


class SeqDataset(Dataset):
    def __init__(self, rows, encoder):
        self.rows = rows
        self.encoder = encoder

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return self.encoder(row["sequence"]), float(row["y"])


def train_torch(model, train_rows, val_rows, encoder, epochs, batch_size, lr, patience, target_fn=None):
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train_loader = DataLoader(SeqDataset(train_rows, encoder), batch_size=batch_size, shuffle=True)
    best_state = None
    best_mae = float("inf")
    stale = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb = xb.to(DEVICE).float()
            yb = yb.to(DEVICE).float()
            if target_fn is not None:
                yb = target_fn(yb)
            opt.zero_grad()
            pred = model(xb)
            loss = nn.functional.mse_loss(pred, yb)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        y_val, p_val = predict_torch(model, val_rows, encoder, target_fn=target_fn, invert=target_fn is not None)
        val = metrics(y_val, p_val)
        history.append(dict(epoch=epoch, train_mse=float(np.mean(losses)), val=val))
        print("epoch", history[-1], flush=True)
        if val["mae"] < best_mae - 1e-6:
            best_mae = val["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_torch(model, rows, encoder, batch_size=64, target_fn=None, invert=False):
    model.eval()
    loader = DataLoader(SeqDataset(rows, encoder), batch_size=batch_size, shuffle=False)
    preds, targets = [], []
    for xb, yb in loader:
        pred = model(xb.to(DEVICE).float()).cpu().numpy()
        if invert:
            pred = -pred
        preds.append(pred)
        targets.append(yb.numpy())
    return np.concatenate(targets), np.concatenate(preds)


class ProtBertRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained("Rostlab/prot_bert")
        hidden = self.bert.config.hidden_size
        self.regressor = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 512),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.regressor(out.pooler_output).squeeze(-1)


def space_sequence(sequence):
    return " ".join(sequence.upper())


def train_protbert(train_rows, val_rows):
    tokenizer = BertTokenizer.from_pretrained("Rostlab/prot_bert", do_lower_case=False)
    model = ProtBertRegressor().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=3e-3)

    def encode_batch(rows):
        texts = [space_sequence(r["sequence"]) for r in rows]
        enc = tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        y = torch.tensor([-float(r["y"]) for r in rows], dtype=torch.float32)
        return enc, y

    best_state = None
    best_mae = float("inf")
    stale = 0
    history = []
    for epoch in range(1, 9):
        model.train()
        losses = []
        order = np.random.permutation(len(train_rows))
        for start in range(0, len(train_rows), 8):
            batch_rows = [train_rows[i] for i in order[start:start + 8]]
            enc, y = encode_batch(batch_rows)
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            y = y.to(DEVICE)
            opt.zero_grad()
            pred = model(enc["input_ids"], enc["attention_mask"])
            loss = nn.functional.mse_loss(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        y_val, p_val = predict_protbert(model, tokenizer, val_rows)
        val = metrics(y_val, p_val)
        history.append(dict(epoch=epoch, train_mse=float(np.mean(losses)), val=val))
        print("protbert", history[-1], flush=True)
        if val["mae"] < best_mae - 1e-6:
            best_mae = val["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 2:
                break
    model.load_state_dict(best_state)
    return model, tokenizer, history


@torch.no_grad()
def predict_protbert(model, tokenizer, rows, batch_size=16):
    model.eval()
    preds, targets = [], []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        texts = [space_sequence(r["sequence"]) for r in batch]
        enc = tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        pred = model(enc["input_ids"], enc["attention_mask"]).cpu().numpy()
        preds.append(-pred)
        targets.append(np.array([float(r["y"]) for r in batch], dtype=float))
    return np.concatenate(targets), np.concatenate(preds)


def fit_rf(train_rows, val_rows):
    x_train = np.vstack([composition(r["sequence"]) for r in train_rows])
    y_train = np.array([float(r["y"]) for r in train_rows])
    x_val = np.vstack([composition(r["sequence"]) for r in val_rows])
    y_val = np.array([float(r["y"]) for r in val_rows])
    model = RandomForestRegressor(
        n_estimators=300,
        random_state=17,
        n_jobs=-1,
        min_samples_leaf=2,
    )
    model.fit(x_train, y_train)
    return model, metrics(y_val, model.predict(x_val))


def maybe_retain(name, val, current_name, current_val):
    if better(val, current_val):
        return name, val, True
    return current_name, current_val, False


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(17)
    np.random.seed(17)
    report = {}

    mic = load_rows("ecoli_mic")
    print("train Witten", flush=True)
    witten, witten_hist = train_torch(
        WittenCNN(),
        mic["train"],
        mic["val"],
        lambda s: torch.tensor(witten_tensor(s)),
        epochs=60,
        batch_size=64,
        lr=1e-3,
        patience=5,
    )
    y_val, p_val = predict_torch(witten, mic["val"], lambda s: torch.tensor(witten_tensor(s)))
    witten_val = metrics(y_val, p_val)
    torch.save(witten.state_dict(), OUT / "ecoli_mic_witten.pt")
    n_long = sum(len(r["sequence"]) > WITTEN_MAX_LEN for r in mic["val"])

    print("train ProtBERT", flush=True)
    protbert, tokenizer, protbert_hist = train_protbert(mic["train"], mic["val"])
    y_val, p_val = predict_protbert(protbert, tokenizer, mic["val"])
    protbert_val = metrics(y_val, p_val)
    torch.save(protbert.state_dict(), OUT / "ecoli_mic_protbert.pt")
    protbert.cpu()
    torch.cuda.empty_cache()

    selected = "modification_finetune"
    selected_val = SELECTED_VAL["ecoli_mic"]
    retained = {}
    selected, selected_val, retained["witten"] = maybe_retain("witten", witten_val, selected, selected_val)
    selected, selected_val, retained["protbert"] = maybe_retain("protbert", protbert_val, selected, selected_val)
    report["ecoli_mic"] = dict(
        witten=dict(val=witten_val, history=witten_hist, val_truncated=n_long),
        protbert=dict(val=protbert_val, history=protbert_hist),
        retained=retained,
        selected=selected,
        selected_val=selected_val,
        val_spearman_bar=0.60,
        val_meets_bar=(selected_val["spearman"] or -1) >= 0.60,
    )

    hc50 = load_rows("hc50")
    print("train HC50 RF", flush=True)
    rf, rf_val = fit_rf(hc50["train"], hc50["val"])
    import pickle

    (OUT / "hc50_composition_rf.pkl").write_bytes(pickle.dumps(rf))
    selected = "sequence_finetune"
    selected_val = SELECTED_VAL["hc50"]
    selected, selected_val, retain_rf = maybe_retain("composition_rf", rf_val, selected, selected_val)
    report["hc50"] = dict(
        composition_rf=dict(val=rf_val),
        retained=dict(composition_rf=retain_rf),
        selected=selected,
        selected_val=selected_val,
        val_spearman_bar=0.50,
        val_meets_bar=(selected_val["spearman"] or -1) >= 0.50,
    )
    (OUT / "literature_val.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: dict(selected=v["selected"], selected_val=v["selected_val"], val_meets_bar=v["val_meets_bar"]) for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main()
