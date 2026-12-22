"""Training losses and evaluation metrics for REP-004."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.nn import functional as F


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def move_batch(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def sequence_class_weights(dataset, key: str, classes: int, cap: float = 20.0) -> torch.Tensor:
    counts = torch.ones(classes, dtype=torch.float64)
    counts[0] = 0
    for index in range(len(dataset)):
        values = dataset[index][key]
        for value in values[values != 0]:
            counts[int(value)] += 1
    weights = torch.ones(classes, dtype=torch.float32)
    weights[1:] = torch.sqrt(counts[1:].max() / counts[1:]).clamp(max=cap).float()
    weights[0] = 0
    return weights


def categorical_weights(dataset, key: str, classes: int, cap: float = 20.0) -> torch.Tensor:
    counts = torch.ones(classes, dtype=torch.float64)
    for index in range(len(dataset)):
        counts[int(dataset[index][key])] += 1
    return torch.sqrt(counts.max() / counts).clamp(max=cap).float()


def reconstruction_loss(output: dict, batch: dict, weights: dict, config: dict) -> torch.Tensor:
    aa = F.cross_entropy(output["aa_logits"].transpose(1, 2), batch["aa_ids"], ignore_index=0)
    mod = F.cross_entropy(
        output["mod_logits"].transpose(1, 2), batch["mod_ids"], weight=weights["mod"], ignore_index=0
    )
    stereo = F.cross_entropy(
        output["stereo_logits"].transpose(1, 2),
        batch["stereo_ids"],
        weight=weights["stereo"],
        ignore_index=0,
    )
    n_term = F.cross_entropy(output["n_term_logits"], batch["n_term_id"], weight=weights["n"])
    c_term = F.cross_entropy(output["c_term_logits"], batch["c_term_id"], weight=weights["c"])
    return (
        config["lambda_aa"] * aa
        + config["lambda_mod"] * mod
        + config["lambda_stereo"] * stereo
        + config["lambda_terminal"] * (n_term + c_term)
    )


@torch.inference_mode()
def evaluate(model, loader, device, weights: dict, config: dict, none_mod_id: int) -> dict:
    model.eval()
    total_loss = batches = aa_correct = stereo_correct = positions = 0
    modified_correct = modified_total = whole = n_correct = c_correct = length_correct = peptides = 0
    confusion = np.zeros((model.config["mod_size"], model.config["mod_size"]), dtype=np.int64)
    for batch in loader:
        batch = move_batch(batch, device)
        output = model(batch)
        total_loss += float(reconstruction_loss(output, batch, weights, config).cpu())
        batches += 1
        mask = batch["attention_mask"]
        aa = output["aa_logits"].argmax(-1)
        mod = output["mod_logits"].argmax(-1)
        stereo = output["stereo_logits"].argmax(-1)
        n_term = output["n_term_logits"].argmax(-1)
        c_term = output["c_term_logits"].argmax(-1)
        presence = output["presence_logits"].argmax(-1).bool()
        length_match = presence.sum(1) == mask.sum(1)
        aa_correct += int(((aa == batch["aa_ids"]) & mask).sum().cpu())
        stereo_correct += int(((stereo == batch["stereo_ids"]) & mask).sum().cpu())
        positions += int(mask.sum().cpu())
        modified = (batch["mod_ids"] != none_mod_id) & mask
        modified_correct += int(((mod == batch["mod_ids"]) & modified).sum().cpu())
        modified_total += int(modified.sum().cpu())
        true_mod = batch["mod_ids"][mask].cpu().numpy()
        pred_mod = mod[mask].cpu().numpy()
        np.add.at(confusion, (true_mod, pred_mod), 1)
        exact = (
            (((aa == batch["aa_ids"]) | ~mask).all(1))
            & (((mod == batch["mod_ids"]) | ~mask).all(1))
            & (((stereo == batch["stereo_ids"]) | ~mask).all(1))
            & (n_term == batch["n_term_id"])
            & (c_term == batch["c_term_id"])
            & length_match
        )
        whole += int(exact.sum().cpu())
        n_correct += int((n_term == batch["n_term_id"]).sum().cpu())
        c_correct += int((c_term == batch["c_term_id"]).sum().cpu())
        length_correct += int(length_match.sum().cpu())
        peptides += mask.shape[0]
    f1s, per_class = [], {}
    for label in range(1, confusion.shape[0]):
        tp = confusion[label, label]
        fp = confusion[:, label].sum() - tp
        fn = confusion[label, :].sum() - tp
        score = float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0
        f1s.append(score)
        per_class[str(label)] = score
    return {
        "loss": total_loss / max(batches, 1),
        "aa_accuracy": aa_correct / max(positions, 1),
        "mod_macro_f1": float(np.mean(f1s)),
        "modified_site_accuracy": modified_correct / max(modified_total, 1),
        "stereo_accuracy": stereo_correct / max(positions, 1),
        "n_term_accuracy": n_correct / max(peptides, 1),
        "c_term_accuracy": c_correct / max(peptides, 1),
        "length_accuracy": length_correct / max(peptides, 1),
        "whole_peptide_reconstruction": whole / max(peptides, 1),
        "n_peptides": peptides,
        "n_modified_sites": modified_total,
        "mod_f1_by_id": per_class,
    }
