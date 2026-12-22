"""Same-budget REP-004 AE control on the graph experiment ID set.

Trains MonotonicModifiedPeptideAutoencoder with matching seed / steps / batch
size so architecture comparisons are not confounded by data scale alone.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from device_util import resolve_device
from graphs import CAP, ROOT, Peptide, read_records

REP = ROOT / "representation" / "rep004"
sys.path.insert(0, str(REP / "src"))
from m1_peptide.dataset import PeptideDataset, load_vocab  # noqa: E402
from m1_peptide.model import MonotonicModifiedPeptideAutoencoder  # noqa: E402


def peptide_batch(peptides, vocabs, device):
    max_length = 64
    aa, mod, stereo, mask = [], [], [], []
    n_term, c_term = [], []
    for peptide in peptides:
        length = len(peptide.seq)
        aa_ids = [vocabs["aa"][ch] for ch in peptide.seq] + [0] * (max_length - length)
        stereo_ids = []
        mod_ids = []
        for i in range(length):
            if i in peptide.d:
                stereo_ids.append(vocabs["stereo"]["D"])
                mod_ids.append(vocabs["mod"]["D_ISOMER"])
            else:
                stereo_ids.append(vocabs["stereo"]["L"])
                mod_ids.append(vocabs["mod"]["NONE"])
        stereo_ids += [0] * (max_length - length)
        mod_ids += [0] * (max_length - length)
        row_mask = [True] * length + [False] * (max_length - length)
        aa.append(aa_ids)
        mod.append(mod_ids)
        stereo.append(stereo_ids)
        mask.append(row_mask)
        n_term.append(vocabs["n"][CAP[peptide.n]])
        c_term.append(vocabs["c"]["AMIDATION" if peptide.c else "NONE"])
    return {
        "aa_ids": torch.tensor(aa, device=device),
        "mod_ids": torch.tensor(mod, device=device),
        "stereo_ids": torch.tensor(stereo, device=device),
        "attention_mask": torch.tensor(mask, device=device),
        "n_term_id": torch.tensor(n_term, device=device),
        "c_term_id": torch.tensor(c_term, device=device),
    }


@torch.no_grad()
def evaluate(model, peptides, vocabs, device, chunk=64):
    model.eval()
    whole = aa_correct = sites = n_correct = c_correct = 0
    for start in range(0, len(peptides), chunk):
        batch = peptide_batch(peptides[start:start + chunk], vocabs, device)
        out = model.decode(model.encode(batch))
        mask = batch["attention_mask"]
        ok = (mask == out["presence_logits"].argmax(-1).bool()).all(1)
        for key in ("aa", "mod", "stereo"):
            correct = out[f"{key}_logits"].argmax(-1) == batch[f"{key}_ids"]
            ok &= (correct | ~mask).all(1)
            if key == "aa":
                aa_correct += int((correct & mask).sum())
        for key in ("n_term", "c_term"):
            correct = out[f"{key}_logits"].argmax(-1) == batch[f"{key}_id"]
            ok &= correct
            if key == "n_term":
                n_correct += int(correct.sum())
            else:
                c_correct += int(correct.sum())
        sites += int(mask.sum())
        whole += int(ok.sum())
    n = len(peptides)
    return dict(
        whole=whole / n,
        aa=aa_correct / sites,
        n=n_correct / n,
        c=c_correct / n,
        sites=sites,
        n_peptides=n,
    )


def load_peptides_from_report(report_path: Path):
    report = json.loads(report_path.read_text())
    data, _ = read_records()
    sets = {}
    for key, ids in report["ids"].items():
        lookup = dict(data[key])
        peptides = [lookup[pid] for pid in ids]
        sets[key] = peptides
    return sets, report


def sample_sets(train_n, val_n, seed):
    data, audit = read_records()
    sets, ids = {}, {}
    for i, (key, records) in enumerate(sorted(data.items())):
        if key.endswith("test"):
            continue
        rows = list(records)
        random.Random(seed + i).shuffle(rows)
        limit = train_n if key.endswith("train") else val_n
        chosen = rows if limit < 0 else rows[:limit]
        ids[key] = [pid for pid, _ in chosen]
        sets[key] = [pep for _, pep in chosen]
    return sets, ids, audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--split-seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--train", type=int, default=256)
    parser.add_argument("--val", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--token-dim", type=int, default=48, help="48≈graph width; 128=original REP-004")
    parser.add_argument("--match-report", type=Path, default=None, help="reuse IDs from a graph run report.json")
    args = parser.parse_args()

    device = resolve_device(args.device)
    folder = Path(args.out)
    folder.mkdir(exist_ok=False, parents=True)
    vocab_dir = ROOT / "data/peptides/vocab"
    vocabs = {
        "aa": load_vocab(vocab_dir, "aa_vocab.json"),
        "mod": load_vocab(vocab_dir, "mod_vocab.json"),
        "stereo": load_vocab(vocab_dir, "stereo_vocab.json"),
        "n": load_vocab(vocab_dir, "n_term_vocab.json"),
        "c": load_vocab(vocab_dir, "c_term_vocab.json"),
    }
    if args.match_report:
        sets, matched = load_peptides_from_report(args.match_report)
        ids = matched["ids"]
        audit = matched.get("audit")
    else:
        sets, ids, audit = sample_sets(args.train, args.val, args.split_seed)

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    model = MonotonicModifiedPeptideAutoencoder(
        aa_size=len(vocabs["aa"]),
        mod_size=len(vocabs["mod"]),
        stereo_size=len(vocabs["stereo"]),
        n_term_size=len(vocabs["n"]),
        c_term_size=len(vocabs["c"]),
        token_dim=args.token_dim,
        content_dim=15,
        layers=2,
        heads=4 if args.token_dim % 4 == 0 else 2,
        dropout=0.0,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    train = sets["source_train"] + sets["target_train"]
    rng = random.Random(args.seed)
    model.train()
    for step in range(args.steps):
        batch = peptide_batch(rng.choices(train, k=args.batch_size), vocabs, device)
        out = model(batch)
        loss = (
            F.cross_entropy(out["aa_logits"].transpose(1, 2), batch["aa_ids"], ignore_index=0)
            + F.cross_entropy(out["mod_logits"].transpose(1, 2), batch["mod_ids"], ignore_index=0)
            + F.cross_entropy(out["stereo_logits"].transpose(1, 2), batch["stereo_ids"], ignore_index=0)
            + F.cross_entropy(out["n_term_logits"], batch["n_term_id"])
            + F.cross_entropy(out["c_term_logits"], batch["c_term_id"])
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()

    metrics = {
        "source_val": evaluate(model, sets["source_val"], vocabs, device),
        "target_val": evaluate(model, sets["target_val"], vocabs, device),
    }
    # Also score the full eligible target validation set when using a subset report.
    data, _ = read_records()
    full_target = [p for _, p in data["target_val"]]
    metrics["target_val_full"] = evaluate(model, full_target, vocabs, device)

    state = {
        "state_dict": model.state_dict(),
        "model_config": model.config,
        "token_dim": args.token_dim,
    }
    torch.save(state, folder / "rep004_budget.pt")
    report = dict(
        config=vars(args),
        ids=ids,
        audit=audit,
        parameters=sum(p.numel() for p in model.parameters()),
        metrics=metrics,
        device=str(device),
    )
    # Path args are not JSON-serializable by default.
    report["config"]["match_report"] = str(args.match_report) if args.match_report else None
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
