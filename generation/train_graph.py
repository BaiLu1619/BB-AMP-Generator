"""Train graph representation / VAE pilots. Never fits or evaluates on test."""
from __future__ import annotations

import argparse
import json
import random
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from device_util import device_report, move_batch, resolve_device
from flow import Velocity, bandwidth, evaluate, train_flow
from graphs import AA, batch, graph, read_records
from model import GraphVAE, flatten, parse_attr_mask


@torch.no_grad()
def encode(model, graphs, device, chunk=32):
    outs = []
    for start in range(0, len(graphs), chunk):
        data = move_batch(batch(graphs[start:start + chunk]), device)
        outs.append(model.encode(data)[0])
    return torch.cat(outs)


@torch.no_grad()
def reconstruction(model, z, truth):
    pred = model.predict(z)
    mask, heads = model.decode(z)
    aa = torch.tensor([AA.index(a) for p in truth for a in p.seq], device=z.device)
    d = torch.tensor([int(i in p.d) for p in truth for i in range(len(p.seq))], device=z.device)
    d_hat = heads[1][mask].argmax(1)
    tp = int((d * d_hat).sum())
    # Masked-site joint accuracy: AA and stereo both correct on every non-PAD site.
    aa_hat = heads[0][mask].argmax(1)
    stereo_ok = (aa_hat == aa) & (d_hat == d)
    return dict(
        whole=sum(p == q for p, q in zip(pred, truth)) / len(truth),
        aa_correct=int((aa_hat == aa).sum()),
        sites=len(d),
        joint_correct=int(stereo_ok.sum()),
        d_tp=tp,
        d_pred=int(d_hat.sum()),
        d_true=int(d.sum()),
        d_f1=2 * tp / int(d.sum() + d_hat.sum()) if int(d.sum() + d_hat.sum()) else None,
        n_correct=sum(i == p.n for i, p in zip(heads[2].argmax(1).tolist(), truth)),
        c_correct=sum(i == p.c for i, p in zip(heads[3].argmax(1).tolist(), truth)),
        rejected=pred.count(None),
        n=len(pred),
    )


def experiment(cfg, mode, branch, sets, folder, device, attr_mask):
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    model = GraphVAE(cfg.width, mode, branch, attr_mask=attr_mask).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    rng = random.Random(cfg.seed)
    train = sets["source_train"][0] + sets["target_train"][0]
    probe = move_batch(batch(train[:16] + train[-16:]), device)
    sample = not cfg.ae

    def check():
        with torch.no_grad():
            return [float(t) for t in model.objective(probe, cfg.beta, False)[1:]]

    initial = check()
    for step in range(cfg.steps):
        data = move_batch(batch(rng.choices(train, k=cfg.batch_size)), device)
        beta = 0.0 if cfg.ae else cfg.beta * min(1, (step + 1) / (0.3 * max(cfg.steps, 1)))
        loss, _, _ = model.objective(data, beta, sample=sample)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
    result = dict(
        initial_rec_kl=initial,
        final_rec_kl=check(),
        parameters=sum(p.numel() for p in model.parameters()),
        attr_mask=sorted(attr_mask),
        ae=cfg.ae,
    )
    model.eval().requires_grad_(False)
    codes = {k: encode(model, v[0], device) for k, v in sets.items()}
    for key in ("source_val", "target_val"):
        result[key] = reconstruction(model, codes[key], sets[key][1])
    state = {
        "vae": model.state_dict(),
        "width": cfg.width,
        "mode": mode,
        "branch": branch,
        "attr_mask": sorted(attr_mask),
        "ae": cfg.ae,
    }
    if branch == "both" and mode == "attention" and cfg.flow > 0 and not attr_mask:
        z = {k: flatten(v) for k, v in codes.items()}

        def labels(split):
            return torch.tensor(
                [p.condition() for p in sets["target_" + split][1]],
                dtype=torch.float,
                device=device,
            )

        src, tgt, c = z["source_train"], z["target_train"], labels("train")
        bw = bandwidth(tgt[: min(512, len(tgt))])
        velocity = Velocity().to(device)
        train_flow(velocity, src, tgt, c, bw, cfg.flow, cfg.seed + 1)
        result["bandwidth2"] = bw.item()
        val = z["target_val"]
        base = z["source_val"]
        fixed = base[
            torch.randint(
                len(base),
                (len(val),),
                generator=torch.Generator(device="cpu").manual_seed(cfg.seed + 2),
            ).to(device)
        ]
        for name, weight in [("cfm", None), ("terminal", 0.0), ("terminal_bb", 0.2)]:
            net = deepcopy(velocity)
            if weight is not None:
                train_flow(net, src, tgt, c, bw, cfg.flow, cfg.seed + 3, weight)
            result[name] = evaluate(net, model, fixed, val, labels("val"), bw)
            state[name] = net.state_dict()
    key = mode + "_" + branch
    torch.save(state, folder / (key + ".pt"))
    print(key, json.dumps(result), flush=True)
    return result


def limit_records(records, limit, seed):
    records = list(records)
    random.Random(seed).shuffle(records)
    if limit is None or limit < 0:
        return records
    return records[:limit]


def main():
    parser = argparse.ArgumentParser(description="Graph VAE / AE representation training")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:0")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--split-seed", type=int, default=17)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--flow", type=int, default=80, help="CFM steps; 0 disables flow")
    parser.add_argument("--train", type=int, default=256, help="per-domain train size; -1 = all")
    parser.add_argument("--val", type=int, default=96, help="per-domain val size; -1 = all")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--beta", type=float, default=0.001)
    parser.add_argument("--ae", action="store_true", help="deterministic AE: beta=0, no posterior sample")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument(
        "--attr-mask",
        default="",
        help="comma channels to zero at input: aa,stereo,n_term,c_term or all",
    )
    parser.add_argument(
        "--pool",
        default="attention",
        choices=["attention", "mean", "sum"],
        help="pooling for the primary both-branch run",
    )
    cfg = parser.parse_args()
    if cfg.ae:
        cfg.beta = 0.0
    attr_mask = parse_attr_mask(cfg.attr_mask)
    device = resolve_device(cfg.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    folder = Path(cfg.out)
    folder.mkdir(exist_ok=False, parents=True)
    data, audit = read_records()
    sets = {}
    report = dict(
        config=vars(cfg),
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=sys.version,
        device=device_report(device),
        attr_mask=sorted(attr_mask),
        audit=audit,
        ids={},
        results={},
    )

    def save():
        (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    for i, (key, records) in enumerate(sorted(data.items())):
        if key.endswith("test"):
            continue
        limit = cfg.train if key.endswith("train") else cfg.val
        chosen = limit_records(records, limit, cfg.split_seed + i)
        ids, peptides = zip(*chosen) if chosen else ([], [])
        report["ids"][key] = list(ids)
        sets[key] = ([graph(p) for p in peptides], list(peptides))
    save()
    variants = [(cfg.pool, "both")]
    if cfg.controls:
        variants = [
            ("attention", "both"),
            ("mean", "both"),
            ("sum", "both"),
            ("attention", "atom"),
            ("attention", "residue"),
        ]
        if attr_mask:
            # Under a fixed attribute mask, pool mean by default for the branch ablation.
            variants = [
                ("mean", "both"),
                ("mean", "atom"),
                ("mean", "residue"),
                ("attention", "both"),
            ]
    for mode, branch in variants:
        report["results"][mode + "_" + branch] = experiment(
            cfg, mode, branch, sets, folder, device, attr_mask
        )
        save()


if __name__ == "__main__":
    main()
