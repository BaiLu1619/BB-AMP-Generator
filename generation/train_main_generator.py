"""V016: separate terminal MMD from Benamou-Brenier action. Thresholds fixed first."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import torch

from audit_latent import encode_rep, load_rep
from device_util import resolve_device
from flow import Velocity, bandwidth, evaluate, train_flow
from graphs import read_records
from model import flatten
from generation_stage import (
    BASE_STEPS,
    BB_ACCEPT_DROP_MAX,
    BB_MATCH_DROP_MAX,
    BB_WEIGHT,
    BRANCH_STEPS,
    EVAL_STEPS,
    PredictAdapter,
    batched_predict,
    rep_predict,
)

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results"
OUT = RUNS / "main_generator"


def fit_branch(src, tgt, cond, seed, init, weight, endpoint):
    net = Velocity().to(src.device)
    net.load_state_dict(init)
    bw = bandwidth(tgt[: min(512, len(tgt))])
    train_flow(net, src, tgt, cond, bw, BRANCH_STEPS, seed, weight, endpoint=endpoint)
    return net, bw


def decide(results):
    rows = [results[f"seed{s}"] for s in (17, 18, 19)]
    passed = all(
        row["bb_vs_endpoint"]["action_drop"] > 0
        and row["bb_vs_endpoint"]["match_drop"] <= BB_MATCH_DROP_MAX
        and row["bb_vs_endpoint"]["accept_drop"] <= BB_ACCEPT_DROP_MAX
        for row in rows
    )
    return dict(
        bb_in_main_method=passed,
        comparison="bb_minus_endpoint",
        match_drop_max=BB_MATCH_DROP_MAX,
        accept_drop_max=BB_ACCEPT_DROP_MAX,
        bb_weight=BB_WEIGHT,
        encoder="encoder_seed18",
        generation_source="empirical_encoding",
    )


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    device = resolve_device("cuda" if torch.cuda.is_available() else "cpu")
    records, _ = read_records()
    splits = {
        key: [peptide for _, peptide in records[key]]
        for key in ("source_train", "target_train", "source_val", "target_val")
    }
    rep, vocabs, peptide_batch = load_rep(RUNS / "encoder_seed18" / "rep004_budget.pt", device)
    codes = {
        key: flatten(encode_rep(rep, splits[key], vocabs, peptide_batch, device)).to(device)
        for key in splits
    }
    cond = {
        split: torch.tensor(
            [p.condition() for p in splits[f"target_{split}"]], dtype=torch.float, device=device
        )
        for split in ("train", "val")
    }
    predict = lambda z: batched_predict(lambda batch: rep_predict(rep, batch, vocabs), z)
    OUT.mkdir(parents=True, exist_ok=False)
    results = {}
    arms = (
        ("cfm", None, False),
        ("endpoint", None, True),
        ("bb", BB_WEIGHT, True),
    )
    for seed in (17, 18, 19):
        torch.manual_seed(seed)
        base = Velocity().to(device)
        bw = bandwidth(codes["target_train"][: min(512, len(codes["target_train"]))])
        train_flow(base, codes["source_train"], codes["target_train"], cond["train"], bw, BASE_STEPS, seed, None)
        init = deepcopy(base.state_dict())
        generator = torch.Generator(device="cpu").manual_seed(seed + 7)
        choice = torch.randint(len(codes["source_val"]), (len(codes["target_val"]),), generator=generator)
        fixed = codes["source_val"][choice]
        row = {}
        for label, weight, endpoint in arms:
            net, _ = fit_branch(
                codes["source_train"], codes["target_train"], cond["train"], seed + 1, init, weight, endpoint
            )
            metrics = evaluate(
                net, PredictAdapter(predict), fixed, codes["target_val"], cond["val"], bw, EVAL_STEPS
            )
            row[label] = metrics
            torch.save(net.state_dict(), OUT / f"{label}_s{seed}.pt")
        row["bb_vs_endpoint"] = dict(
            action_drop=row["endpoint"]["action"] - row["bb"]["action"],
            match_drop=row["endpoint"]["condition_exact"] - row["bb"]["condition_exact"],
            accept_drop=row["endpoint"]["template_accept"] - row["bb"]["template_accept"],
        )
        row["endpoint_vs_cfm"] = dict(
            action_drop=row["cfm"]["action"] - row["endpoint"]["action"],
            match_gain=row["endpoint"]["condition_exact"] - row["cfm"]["condition_exact"],
            accept_drop=row["cfm"]["template_accept"] - row["endpoint"]["template_accept"],
        )
        results[f"seed{seed}"] = row
        print(seed, json.dumps(row), flush=True)
    decision = decide(results)
    (OUT / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()
