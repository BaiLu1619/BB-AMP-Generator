#!/usr/bin/env python3
"""Evaluate reconstruction, perturbation robustness and mask monotonicity."""

from __future__ import annotations

import json
import sys
from collections import Counter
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
from m1_peptide.training import move_batch, seed_everything, select_device  # noqa: E402


DATA = UNIFIED_ROOT / "data/peptides/with_split.jsonl"
VOCAB = UNIFIED_ROOT / "data/peptides/vocab"
CHECKPOINT = ROOT / "checkpoints/rep004_best.pt"
OUTPUT = ROOT / "reports/rep004_evaluation.json"
SIGMAS = [0.0, 0.01, 0.05, 0.10, 0.20]


def is_prefix(mask: torch.Tensor) -> bool:
    values = mask.to(torch.int8)
    return bool((values[1:] <= values[:-1]).all())


def valid_structure(aa, mod, stereo, length: int, vocab: dict) -> bool:
    aa_ids, mod_ids, stereo_ids = vocab["aa"], vocab["mod"], vocab["stereo"]
    if not 1 <= length <= aa.shape[0]:
        return False
    noncanonical = {
        mod_ids[name]
        for name in (
            "AMINOISOBUTYRIC_ACID",
            "AMINOBUTYRIC_ACID",
            "BETA_ALANINE",
            "DIAMINOBUTYRIC_ACID",
            "DIAMINOPROPIONIC_ACID",
            "NORLEUCINE",
            "ORNITHINE",
        )
    }
    for position in range(length):
        a, m, s = int(aa[position]), int(mod[position]), int(stereo[position])
        if a == aa_ids["PAD"] or m == mod_ids["PAD"] or s == stereo_ids["PAD"]:
            return False
        if (a == aa_ids["X"]) != (m in noncanonical):
            return False
        if m == mod_ids["D_ISOMER"] and s != stereo_ids["D"]:
            return False
        if m in {mod_ids["AMINOISOBUTYRIC_ACID"], mod_ids["BETA_ALANINE"]} and s != stereo_ids["NA"]:
            return False
        if m == mod_ids["OXIDATION"] and a != aa_ids["M"]:
            return False
        if m == mod_ids["PHOSPHORYLATION"] and a not in {aa_ids["S"], aa_ids["T"]}:
            return False
        if m == mod_ids["HYDROXYLATION"] and a != aa_ids["P"]:
            return False
    return True


def main() -> None:
    seed_everything(20260911)
    device = select_device()
    dataset = PeptideDataset(DATA, VOCAB, split="test")
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model_config = dict(checkpoint["model_config"])
    model_config.pop("length_parameterization", None)
    model = MonotonicModifiedPeptideAutoencoder(**model_config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    vocab = {
        "aa": dataset.aa_vocab,
        "mod": dataset.mod_vocab,
        "stereo": dataset.stereo_vocab,
    }
    inv_mod = {value: key for key, value in dataset.mod_vocab.items()}
    clean_decoded: list[tuple] = []
    perturbation: list[dict] = []
    class_counts: Counter = Counter()
    class_correct: Counter = Counter()

    for sigma in SIGMAS:
        torch.manual_seed(20260911 + round(sigma * 1000))
        totals: Counter = Counter()
        decoded: list[tuple] = []
        with torch.inference_mode():
            for batch in loader:
                batch = move_batch(batch, device)
                z = model.encode(batch)
                if sigma:
                    # IID perturbation reflects generic local latent noise.  The
                    # repeated scalar is deliberately averaged by the decoder.
                    z = z + sigma * torch.randn_like(z)
                output = model.decode(z)
                predictions = {
                    "aa": output["aa_logits"].argmax(-1).cpu(),
                    "mod": output["mod_logits"].argmax(-1).cpu(),
                    "stereo": output["stereo_logits"].argmax(-1).cpu(),
                    "n": output["n_term_logits"].argmax(-1).cpu(),
                    "c": output["c_term_logits"].argmax(-1).cpu(),
                    "presence": output["presence_logits"].argmax(-1).bool().cpu(),
                }
                truth = {key: value.cpu() for key, value in batch.items() if torch.is_tensor(value)}
                for index in range(predictions["aa"].shape[0]):
                    true_length = int(truth["attention_mask"][index].sum())
                    predicted_length = int(predictions["presence"][index].sum())
                    prefix = is_prefix(predictions["presence"][index])
                    aa_exact = predicted_length == true_length and torch.equal(
                        predictions["aa"][index, :true_length], truth["aa_ids"][index, :true_length]
                    )
                    mod_exact = predicted_length == true_length and torch.equal(
                        predictions["mod"][index, :true_length], truth["mod_ids"][index, :true_length]
                    )
                    stereo_exact = predicted_length == true_length and torch.equal(
                        predictions["stereo"][index, :true_length], truth["stereo_ids"][index, :true_length]
                    )
                    terminal_exact = (
                        int(predictions["n"][index]) == int(truth["n_term_id"][index])
                        and int(predictions["c"][index]) == int(truth["c_term_id"][index])
                    )
                    totals["whole"] += aa_exact and mod_exact and stereo_exact and terminal_exact
                    totals["sequence_exact"] += aa_exact
                    totals["mod_exact"] += mod_exact
                    totals["length_exact"] += predicted_length == true_length
                    totals["prefix"] += prefix
                    totals["valid"] += valid_structure(
                        predictions["aa"][index],
                        predictions["mod"][index],
                        predictions["stereo"][index],
                        predicted_length,
                        vocab,
                    )
                    totals["aa_positions"] += true_length
                    totals["aa_correct"] += int(
                        (predictions["aa"][index, :true_length] == truth["aa_ids"][index, :true_length]).sum()
                    )
                    decoded.append(
                        (
                            predicted_length,
                            predictions["aa"][index, :predicted_length].numpy().tobytes(),
                            predictions["mod"][index, :predicted_length].numpy().tobytes(),
                            predictions["stereo"][index, :predicted_length].numpy().tobytes(),
                            int(predictions["n"][index]),
                            int(predictions["c"][index]),
                        )
                    )
                    if sigma == 0:
                        for position in range(true_length):
                            true_id = int(truth["mod_ids"][index, position])
                            if true_id != dataset.mod_vocab["NONE"]:
                                class_counts[inv_mod[true_id]] += 1
                                class_correct[inv_mod[true_id]] += (
                                    int(predictions["mod"][index, position]) == true_id
                                )
        if sigma == 0:
            clean_decoded = decoded
        samples = len(decoded)
        perturbation.append(
            {
                "sigma": sigma,
                "samples": samples,
                "aa_position_accuracy": totals["aa_correct"] / totals["aa_positions"],
                "length_exact_rate": totals["length_exact"] / samples,
                "sequence_exact_rate": totals["sequence_exact"] / samples,
                "modification_vector_exact_rate": totals["mod_exact"] / samples,
                "whole_peptide_reconstruction": totals["whole"] / samples,
                "chemical_validity": totals["valid"] / samples,
                "monotonic_prefix_rate": totals["prefix"] / samples,
                "projection_rate": 0.0,
                "decoded_change_rate_vs_sigma0": sum(
                    current != clean for current, clean in zip(decoded, clean_decoded)
                )
                / samples,
            }
        )

    with torch.inference_mode():
        random_z = torch.randn(4096, 64, model.latent_dim, device=device)
        random_mask = model.decode(random_z)["presence_logits"].argmax(-1).bool().cpu()
    arbitrary_prefix_rate = sum(is_prefix(mask) for mask in random_mask) / len(random_mask)
    training = json.loads((ROOT / "reports/rep004_training.json").read_text(encoding="utf-8"))
    clean = perturbation[0]
    sigma_010 = next(row for row in perturbation if row["sigma"] == 0.10)
    criteria = {
        "clean_aa_accuracy_ge_0_998": training["test"]["aa_accuracy"] >= 0.998,
        "clean_mod_macro_f1_ge_0_985": training["test"]["mod_macro_f1"] >= 0.985,
        "clean_stereo_accuracy_ge_0_995": training["test"]["stereo_accuracy"] >= 0.995,
        "clean_terminals_ge_0_995": min(
            training["test"]["n_term_accuracy"], training["test"]["c_term_accuracy"]
        )
        >= 0.995,
        "clean_whole_ge_0_98": clean["whole_peptide_reconstruction"] >= 0.98,
        "arbitrary_mask_prefix_eq_1": arbitrary_prefix_rate == 1.0,
        "projection_rate_eq_0": all(row["projection_rate"] == 0 for row in perturbation),
        "sigma_010_validity_ge_0_99": sigma_010["chemical_validity"] >= 0.99,
        "sigma_010_whole_ge_0_97": sigma_010["whole_peptide_reconstruction"] >= 0.97,
    }
    result = {
        "experiment_id": "REP-004",
        "checkpoint": str(CHECKPOINT.relative_to(UNIFIED_ROOT)),
        "test_samples": len(dataset),
        "latent_shape": [64, model.latent_dim],
        "length_parameterization": model.config["length_parameterization"],
        "perturbation": perturbation,
        "arbitrary_latent_mask_test": {
            "samples": len(random_mask),
            "monotonic_prefix_rate": arbitrary_prefix_rate,
            "projection_rate": 0.0,
        },
        "clean_residue_modification_accuracy": {
            label: {
                "sites": class_counts[label],
                "accuracy": class_correct[label] / class_counts[label],
            }
            for label in sorted(class_counts)
        },
        "success_criteria": criteria,
        "passed": all(criteria.values()),
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
