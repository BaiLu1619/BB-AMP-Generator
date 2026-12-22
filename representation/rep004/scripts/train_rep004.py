#!/usr/bin/env python3
"""Train REP-004 with a monotonic analytical length channel."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
UNIFIED_ROOT = next(
    parent
    for parent in ROOT.parents
    if (parent / "data").is_dir() and (parent / "representation").is_dir()
)
sys.path.insert(0, str(ROOT / "src"))

from m1_peptide.dataset import PeptideDataset  # noqa: E402
from m1_peptide.model import MonotonicModifiedPeptideAutoencoder  # noqa: E402
from m1_peptide.training import (  # noqa: E402
    categorical_weights,
    evaluate,
    move_batch,
    reconstruction_loss,
    seed_everything,
    select_device,
    sequence_class_weights,
)


DATA = UNIFIED_ROOT / "data/peptides/with_split.jsonl"
VOCAB = UNIFIED_ROOT / "data/peptides/vocab"
CONFIG_PATH = ROOT / "configs/rep004.json"
CHECKPOINT_PATH = ROOT / "checkpoints/rep004_best.pt"
REPORT_PATH = ROOT / "reports/rep004_training.json"


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    seed_everything(config["seed"])
    device = select_device()
    datasets = {
        split: PeptideDataset(DATA, VOCAB, split=split, max_length=config["max_length"])
        for split in ("train", "val", "test")
    }
    generator = torch.Generator().manual_seed(config["seed"])
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=config["batch_size"],
            shuffle=True,
            generator=generator,
        ),
        "val": DataLoader(datasets["val"], batch_size=config["batch_size"], shuffle=False),
        "test": DataLoader(datasets["test"], batch_size=config["batch_size"], shuffle=False),
    }
    train = datasets["train"]
    model = MonotonicModifiedPeptideAutoencoder(
        aa_size=len(train.aa_vocab),
        mod_size=len(train.mod_vocab),
        stereo_size=len(train.stereo_vocab),
        n_term_size=len(train.n_vocab),
        c_term_size=len(train.c_vocab),
        max_length=config["max_length"],
        token_dim=config["token_dim"],
        content_dim=config["content_dim"],
        layers=config["layers"],
        heads=config["heads"],
        dropout=config["dropout"],
        occupancy_temperature=config["occupancy_temperature"],
    ).to(device)
    weights = {
        "mod": sequence_class_weights(train, "mod_ids", len(train.mod_vocab)).to(device),
        "stereo": sequence_class_weights(train, "stereo_ids", len(train.stereo_vocab)).to(device),
        "n": categorical_weights(train, "n_term_id", len(train.n_vocab)).to(device),
        "c": categorical_weights(train, "c_term_id", len(train.c_vocab)).to(device),
    }
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    history: list[dict] = []
    best_score, best_loss, stale = -1.0, float("inf"), 0
    started = time.time()
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        running_loss = 0.0
        for batch in loaders["train"]:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            noise = random.uniform(0.0, config["training_max_noise"])
            output = model(batch, latent_noise_std=noise)
            loss = reconstruction_loss(output, batch, weights, config)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.detach().cpu())
        scheduler.step()
        validation = evaluate(
            model, loaders["val"], device, weights, config, train.mod_vocab["NONE"]
        )
        score = (
            validation["whole_peptide_reconstruction"]
            + 0.2 * validation["mod_macro_f1"]
            + 0.1 * validation["modified_site_accuracy"]
            + 0.05 * validation["n_term_accuracy"]
        )
        entry = {
            "epoch": epoch,
            "train_loss": running_loss / max(len(loaders["train"]), 1),
            "learning_rate": scheduler.get_last_lr()[0],
            "selection_score": score,
            "validation": validation,
        }
        history.append(entry)
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": round(entry["train_loss"], 6),
                    "val_whole": round(validation["whole_peptide_reconstruction"], 6),
                    "val_mod_f1": round(validation["mod_macro_f1"], 6),
                }
            ),
            flush=True,
        )
        improved = score > best_score + 1e-8 or (
            abs(score - best_score) <= 1e-8 and validation["loss"] < best_loss
        )
        if improved:
            best_score, best_loss, stale = score, validation["loss"], 0
            torch.save(
                {
                    "experiment_id": config["experiment_id"],
                    "model_config": model.config,
                    "state_dict": model.state_dict(),
                    "training_config": config,
                    "best_epoch": epoch,
                    "validation": validation,
                    "data_path": str(DATA.relative_to(UNIFIED_ROOT)),
                    "vocab_path": str(VOCAB.relative_to(UNIFIED_ROOT)),
                    "split_sizes": {key: len(value) for key, value in datasets.items()},
                },
                CHECKPOINT_PATH,
            )
        else:
            stale += 1
        if epoch >= config["minimum_epochs"] and stale >= config["early_stopping_patience"]:
            break

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    result = {
        "experiment_id": config["experiment_id"],
        "device": str(device),
        "elapsed_seconds": time.time() - started,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "latent_shape": [config["max_length"], model.latent_dim],
        "length_coordinates": 1,
        "content_coordinates": config["content_dim"],
        "best_epoch": checkpoint["best_epoch"],
        "data_path": checkpoint["data_path"],
        "vocab_path": checkpoint["vocab_path"],
        "split_sizes": checkpoint["split_sizes"],
        "training_config": config,
        "class_weights": {key: value.detach().cpu().tolist() for key, value in weights.items()},
        "validation": evaluate(
            model, loaders["val"], device, weights, config, train.mod_vocab["NONE"]
        ),
        "test": evaluate(
            model, loaders["test"], device, weights, config, train.mod_vocab["NONE"]
        ),
        "history": history,
    }
    REPORT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"best_epoch": result["best_epoch"], "test": result["test"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
