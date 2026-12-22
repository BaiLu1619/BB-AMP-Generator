"""V011 continuity checks, then V012-V014 transport. Thresholds are fixed before scoring."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import torch

from audit_latent import encode_graph, encode_rep, load_graph, load_rep
from device_util import resolve_device
from flow import Velocity, bandwidth, evaluate, train_flow
from graphs import AA, CAP, Peptide, read_records
from model import flatten, unpack

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results"

# Fixed before any generation result is read.
MID_VALID_MIN = 0.80
NEAR_IDENTITY_MIN = 0.50
PRIOR_NN_RATIO_MAX = 3.0
CFM_MATCH_MIN = 0.20
CFM_ACCEPT_MIN = 0.90
BB_WEIGHT = 0.2
BB_MATCH_DROP_MAX = 0.02
BB_ACCEPT_DROP_MAX = 0.02
BASE_STEPS = 2000
BRANCH_STEPS = 1000
EVAL_STEPS = 32


def aa_identity(a, b):
    if a is None or b is None:
        return 0.0
    span = max(len(a.seq), len(b.seq))
    if span == 0:
        return 0.0
    return sum(x == y for x, y in zip(a.seq, b.seq)) / span


def rep_predict(model, z, vocabs):
    inverse_aa = {i: name for name, i in vocabs["aa"].items()}
    inverse_n = {i: name for name, i in vocabs["n"].items()}
    inverse_c = {i: name for name, i in vocabs["c"].items()}
    d_id = vocabs["stereo"]["D"]
    decoded = model.decode(z)
    presence = decoded["presence_logits"].argmax(-1)
    amino = decoded["aa_logits"].argmax(-1)
    stereo = decoded["stereo_logits"].argmax(-1)
    n_hat = decoded["n_term_logits"].argmax(-1)
    c_hat = decoded["c_term_logits"].argmax(-1)
    peptides = []
    for row in range(len(z)):
        length = int(presence[row].sum())
        try:
            seq = "".join(inverse_aa[int(i)] for i in amino[row, :length].tolist())
            if set(seq) - set(AA):
                peptides.append(None)
                continue
            sites = tuple(i for i in range(length) if int(stereo[row, i]) == d_id)
            n_name = inverse_n[int(n_hat[row])]
            c_name = inverse_c[int(c_hat[row])]
            peptides.append(Peptide(seq, sites, CAP.index(n_name), int(c_name == "AMIDATION")))
        except (KeyError, ValueError):
            peptides.append(None)
    return peptides


def batched_predict(predict, z, chunk=64):
    out = []
    for start in range(0, len(z), chunk):
        out.extend(predict(z[start:start + chunk]))
    return out


def nn_ratio(data, prior):
    empirical = torch.cdist(data, data)
    empirical.fill_diagonal_(float("inf"))
    within = empirical.min(1).values.median()
    cross = torch.cdist(prior, data).min(1).values.median()
    return dict(within=float(within), prior=float(cross), ratio=float(cross / within.clamp_min(1e-8)))


def interpolation(predict, z, originals, pairs):
    valid = []
    near = []
    ends = []
    for i, j in pairs:
        points = [(1 - t) * z[i] + t * z[j] for t in (0, 0.25, 0.5, 0.75, 1)]
        decoded = predict(torch.stack(points))
        valid.append(sum(p is not None for p in decoded[1:-1]) / 3)
        near.append(aa_identity(decoded[0], decoded[1]))
        ends.append(aa_identity(decoded[0], originals[i]))
    return dict(
        pairs=len(pairs),
        midpoint_valid=sum(valid) / len(valid),
        identity_0_to_025=sum(near) / len(near),
        endpoint_identity=sum(ends) / len(ends),
    )


def neighborhood(predict, flat, originals, scale, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(flat.shape, generator=generator) * scale
    decoded = batched_predict(predict, unpack(flat + noise.to(flat.device)))
    identity = [aa_identity(a, b) for a, b in zip(decoded, originals)]
    exact = [a == b for a, b in zip(decoded, originals)]
    return dict(scale=scale, aa_identity=sum(identity) / len(identity), exact=sum(exact) / len(exact))


def encode_split(kind, model, extra, peptides, device):
    if kind == "graph":
        return encode_graph(model, peptides, device)
    return encode_rep(model, peptides, extra["vocabs"], extra["batch"], device)


def run_v011(device, records):
    target = [p for _, p in records["target_val"]]
    graph = load_graph(RUNS / "vae_seed18" / "mean_both.pt", device)
    ae = load_graph(RUNS / "graph_ae_seed18" / "mean_both.pt", device)
    rep, vocabs, peptide_batch = load_rep(RUNS / "encoder_seed18" / "rep004_budget.pt", device)
    codes = {
        "vae": encode_split("graph", graph, None, target, device).to(device),
        "ae": encode_split("graph", ae, None, target, device).to(device),
        "rep004": encode_split("rep", rep, {"vocabs": vocabs, "batch": peptide_batch}, target, device).to(device),
    }
    generator = torch.Generator(device="cpu").manual_seed(11)
    left = torch.randperm(len(target), generator=generator)[:100]
    right = torch.randperm(len(target), generator=generator)[:100]
    pairs = list(zip(left.tolist(), right.tolist()))
    predictors = {
        "vae": lambda z: batched_predict(graph.predict, z),
        "ae": lambda z: batched_predict(ae.predict, z),
        "rep004": lambda z: batched_predict(lambda batch: rep_predict(rep, batch, vocabs), z),
    }
    report = {}
    for name in codes:
        flat = flatten(codes[name])
        scale = float(flat.std())
        prior = torch.randn(200, 961)
        report[name] = dict(
            interpolation=interpolation(predictors[name], codes[name], target, pairs),
            noise_0_05=neighborhood(predictors[name], flat, target, 0.05 * scale, 11),
            noise_0_25=neighborhood(predictors[name], flat, target, 0.25 * scale, 11),
            prior_distance=nn_ratio(flat[:200].cpu(), prior),
        )
        item = report[name]
        item["continuous"] = (
            item["interpolation"]["midpoint_valid"] >= MID_VALID_MIN
            and item["interpolation"]["identity_0_to_025"] >= NEAR_IDENTITY_MIN
        )
        item["prior_near_data"] = item["prior_distance"]["ratio"] <= PRIOR_NN_RATIO_MAX
    report["gate"] = dict(
        use_space_for_cfm=report["vae"]["continuous"],
        prior_is_data_manifold=report["vae"]["prior_near_data"],
        thresholds=dict(mid_valid=MID_VALID_MIN, near_identity=NEAR_IDENTITY_MIN, prior_ratio=PRIOR_NN_RATIO_MAX),
    )
    (RUNS / "v011_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def fit_branch(src, tgt, cond, seed, init, weight):
    net = Velocity().to(src.device)
    net.load_state_dict(init)
    bw = bandwidth(tgt[:min(512, len(tgt))])
    train_flow(net, src, tgt, cond, bw, BRANCH_STEPS, seed, weight)
    return net, bw


def train_encoder(name, src, tgt, cond, src_val, tgt_val, cond_val, predict, folder, device):
    folder.mkdir(parents=True, exist_ok=False)
    results = {}
    for seed in (17, 18, 19):
        torch.manual_seed(seed)
        base = Velocity().to(device)
        bw = bandwidth(tgt[:min(512, len(tgt))])
        train_flow(base, src, tgt, cond, bw, BASE_STEPS, seed, None)
        init = deepcopy(base.state_dict())
        cfm, _ = fit_branch(src, tgt, cond, seed + 1, init, None)
        bb, _ = fit_branch(src, tgt, cond, seed + 1, init, BB_WEIGHT)
        generator = torch.Generator(device="cpu").manual_seed(seed + 7)
        choice = torch.randint(len(src_val), (len(tgt_val),), generator=generator)
        fixed = src_val[choice]
        row = {}
        for label, net in (("cfm", cfm), ("bb", bb)):
            metrics = evaluate(net, PredictAdapter(predict), fixed, tgt_val, cond_val, bw, EVAL_STEPS)
            row[label] = metrics
            torch.save(net.state_dict(), folder / f"{label}_s{seed}.pt")
        row["bb_action_drop"] = row["cfm"]["action"] - row["bb"]["action"]
        row["bb_match_drop"] = row["cfm"]["condition_exact"] - row["bb"]["condition_exact"]
        row["bb_accept_drop"] = row["cfm"]["template_accept"] - row["bb"]["template_accept"]
        results[f"seed{seed}"] = row
        print(name, seed, json.dumps(row), flush=True)
    (folder / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


class PredictAdapter:
    """flow.evaluate calls vae.predict."""

    def __init__(self, predict):
        self.predict = predict


def mean_metric(results, branch, key):
    return sum(results[f"seed{s}"][branch][key] for s in (17, 18, 19)) / 3


def decide(v011, graph_results):
    cfm_match = mean_metric(graph_results, "cfm", "condition_exact")
    cfm_accept = mean_metric(graph_results, "cfm", "template_accept")
    usable = cfm_match >= CFM_MATCH_MIN and cfm_accept >= CFM_ACCEPT_MIN
    drops = [graph_results[f"seed{s}"] for s in (17, 18, 19)]
    bb_keeps_endpoint = all(
        row["bb_action_drop"] > 0
        and row["bb_match_drop"] <= BB_MATCH_DROP_MAX
        and row["bb_accept_drop"] <= BB_ACCEPT_DROP_MAX
        for row in drops
    )
    return dict(
        cfm_match=cfm_match,
        cfm_accept=cfm_accept,
        cfm_usable=usable and v011["gate"]["use_space_for_cfm"],
        cfm_numbers_pass=usable,
        space_was_continuous=v011["gate"]["use_space_for_cfm"],
        prior_is_data_manifold=v011["gate"]["prior_is_data_manifold"],
        bb_in_main_method=bool(usable and v011["gate"]["use_space_for_cfm"] and bb_keeps_endpoint),
        generation_source="empirical_encoding",
    )


def main():
    device = resolve_device("cuda" if torch.cuda.is_available() else "cpu")
    records, _ = read_records()
    print("v011", flush=True)
    v011 = run_v011(device, records)
    print(json.dumps(v011["gate"]), flush=True)
    splits = {
        key: [peptide for _, peptide in records[key]]
        for key in ("source_train", "target_train", "source_val", "target_val")
    }
    graph = load_graph(RUNS / "vae_seed18" / "mean_both.pt", device)
    rep, vocabs, peptide_batch = load_rep(RUNS / "encoder_seed18" / "rep004_budget.pt", device)
    graph_codes = {key: flatten(encode_graph(graph, splits[key], device)).to(device) for key in splits}
    rep_codes = {
        key: flatten(encode_rep(rep, splits[key], vocabs, peptide_batch, device)).to(device)
        for key in splits
    }
    graph_cond = {
        split: torch.tensor([p.condition() for p in splits[f"target_{split}"]], dtype=torch.float, device=device)
        for split in ("train", "val")
    }
    print("v012-v014 graph", flush=True)
    graph_results = train_encoder(
        "graph_vae",
        graph_codes["source_train"], graph_codes["target_train"], graph_cond["train"],
        graph_codes["source_val"], graph_codes["target_val"], graph_cond["val"],
        graph.predict, RUNS / "graph_flow", device,
    )
    print("v014 rep004", flush=True)
    rep_results = train_encoder(
        "rep004",
        rep_codes["source_train"], rep_codes["target_train"], graph_cond["train"],
        rep_codes["source_val"], rep_codes["target_val"], graph_cond["val"],
        lambda z: rep_predict(rep, z, vocabs), RUNS / "v014_rep004", device,
    )
    decision = decide(v011, graph_results)
    decision["rep_cfm_match"] = mean_metric(rep_results, "cfm", "condition_exact")
    decision["rep_cfm_accept"] = mean_metric(rep_results, "cfm", "template_accept")
    decision["representation_match_gap"] = decision["cfm_match"] - decision["rep_cfm_match"]
    (RUNS / "v014_decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()
