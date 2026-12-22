"""Replay the existing REP-004 checkpoint on the same eligible validation IDs."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

from device_util import resolve_device
from graphs import ROOT, read_records

rep = ROOT / "representation" / "rep004"
sys.path.insert(0, str(rep / "src"))
from m1_peptide.dataset import PeptideDataset
from m1_peptide.model import MonotonicModifiedPeptideAutoencoder


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/rep004.json")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    ids = dict(read_records()[0]["target_val"])
    ds = PeptideDataset(
        ROOT / "data/modified_peptides/target_common_modified_amp.jsonl",
        ROOT / "data/peptides/vocab",
        split="val",
    )
    ds.rows = [row for row in ds.rows if row["peptide_id"] in ids]
    assert len(ds) == len(ids) and {x["peptide_id"] for x in ds.rows} == ids.keys()
    ck = torch.load(rep / "checkpoints/rep004_best.pt", map_location=device, weights_only=True)
    cfg = dict(ck["model_config"])
    cfg.pop("length_parameterization", None)
    model = MonotonicModifiedPeptideAutoencoder(**cfg).to(device).eval()
    model.load_state_dict(ck["state_dict"])
    stats = Counter()
    for batch in torch.utils.data.DataLoader(ds, batch_size=64):
        batch = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        result = model.decode(model.encode(batch))
        mask = batch["attention_mask"]
        ok = (mask == result["presence_logits"].argmax(-1).bool()).all(1)
        for k in ["aa", "mod", "stereo"]:
            correct = result[k + "_logits"].argmax(-1) == batch[k + "_ids"]
            ok &= (correct | ~mask).all(1)
            stats[k + "_correct"] += int((correct & mask).sum())
        for k in ["n_term", "c_term"]:
            correct = result[k + "_logits"].argmax(-1) == batch[k + "_id"]
            ok &= correct
            stats[k + "_correct"] += int(correct.sum())
        stats["sites"] += int(mask.sum())
        stats["whole_correct"] += int(ok.sum())
    stats.update(n=len(ds), parameters=sum(p.numel() for p in model.parameters()), device=str(device))
    print(stats)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(dict(stats), f, indent=2)


if __name__ == "__main__":
    main()
