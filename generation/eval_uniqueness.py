"""V022 uniqueness audit of frozen generators. Thresholds are fixed first."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from audit_latent import encode_rep, load_rep
from flow import Velocity, integrate
from graphs import read_records
from model import flatten, unpack
from generation_stage import EVAL_STEPS, batched_predict, rep_predict

OUT = HERE / "results" / "uniqueness"
FLOW = HERE / "results" / "main_generator"
ENCODER = HERE / "results" / "encoder_seed18" / "rep004_budget.pt"
ARMS = ("cfm", "endpoint", "bb")
SEEDS = (17, 18, 19)
UNIQUENESS_MIN = 0.90
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def identity(peptide):
    return (peptide.seq, tuple(peptide.d), int(peptide.n), int(peptide.c))


def uniqueness(peptides):
    accepted = [peptide for peptide in peptides if peptide is not None]
    if not accepted:
        return 0.0, 0, 0
    unique = {identity(peptide) for peptide in accepted}
    return len(unique) / len(accepted), len(unique), len(accepted)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records, _ = read_records()
    source = [peptide for _, peptide in records["source_val"]]
    target = [peptide for _, peptide in records["target_val"]]
    train_ids = {
        (peptide.seq, tuple(peptide.d), int(peptide.n), int(peptide.c))
        for _, peptide in records["target_train"]
    }
    encoder, vocabs, peptide_batch = load_rep(ENCODER, DEVICE)
    origin = flatten(encode_rep(encoder, source, vocabs, peptide_batch, DEVICE)).to(DEVICE)
    condition = torch.tensor([peptide.condition() for peptide in target], dtype=torch.float, device=DEVICE)
    rows = []
    for seed in SEEDS:
        generator = torch.Generator(device="cpu").manual_seed(seed + 7)
        choice = torch.randint(len(origin), (len(target),), generator=generator).tolist()
        fixed = origin[choice]
        for arm in ARMS:
            net = Velocity().to(DEVICE).eval()
            net.load_state_dict(torch.load(FLOW / f"{arm}_s{seed}.pt", map_location=DEVICE, weights_only=True))
            end, _ = integrate(net, fixed, condition, EVAL_STEPS)
            decoded = batched_predict(lambda z: rep_predict(encoder, z, vocabs), unpack(end))
            seen = set()
            distinct = []
            distinct_match = 0
            for source_index, wanted, peptide in zip(choice, condition.tolist(), decoded):
                key = (int(source_index), tuple(wanted))
                if key in seen:
                    continue
                seen.add(key)
                distinct.append(peptide)
                distinct_match += int(peptide is not None and peptide.condition() == wanted)
            batch_u, batch_unique, batch_accepted = uniqueness(decoded)
            distinct_u, distinct_unique, distinct_accepted = uniqueness(distinct)
            novel = 0
            if distinct_unique:
                novel = len({identity(peptide) for peptide in distinct if peptide is not None} - train_ids)
            row = dict(
                seed=seed,
                arm=arm,
                n=len(decoded),
                n_distinct_inputs=len(seen),
                batch_uniqueness=batch_u,
                batch_unique=batch_unique,
                batch_accepted=batch_accepted,
                uniqueness=distinct_u,
                unique=distinct_unique,
                accepted=distinct_accepted,
                validity=sum(peptide is not None for peptide in decoded) / len(decoded),
                condition_exact=sum(
                    peptide is not None and peptide.condition() == wanted
                    for peptide, wanted in zip(decoded, condition.tolist())
                )
                / len(decoded),
                distinct_condition_exact=distinct_match / len(distinct),
                novelty=(novel / distinct_unique) if distinct_unique else 0.0,
            )
            rows.append(row)
            print(seed, arm, "uniqueness", round(distinct_u, 4), "distinct", len(seen), flush=True)
            del net
    bb = [row for row in rows if row["arm"] == "bb"]
    passed = all(row["uniqueness"] >= UNIQUENESS_MIN for row in bb)
    payload = dict(
        protocol=dict(
            uniqueness_min=UNIQUENESS_MIN,
            identity="sequence_d_n_c",
            denominator="first occurrence of each source-condition pair, accepted only",
        ),
        seeds=rows,
        bb_passed=passed,
        generator_changed=False,
    )
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
