"""Replay checkpoints, localize reconstruction errors and summarize paired runs."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import torch

from device_util import resolve_device
from graphs import AA, graph, read_records
from model import GraphVAE
from run import encode, reconstruction


@torch.no_grad()
def errors(model, graphs, truth, device):
    z = encode(model, graphs, device)
    mask, heads = model.decode(z)
    pred = heads[0].argmax(2)
    counts = Counter()
    for i, p in enumerate(truth):
        wrong = False
        for j, a in enumerate(p.seq):
            k = "D" if j in p.d else "other"
            counts[k + "_total"] += 1
            if AA[int(pred[i, j])] != a:
                counts[k + "_wrong"] += 1
                wrong = True
        counts["chains_with_AA_error"] += int(wrong)
    return dict(metrics=reconstruction(model, z, truth), errors=dict(counts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs", help="directory containing seed17/18/19")
    parser.add_argument("--out", default=None, help="default: <runs>/diagnosis.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", default="17,18,19")
    args = parser.parse_args()
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    data, _ = read_records()
    rows = {}
    reference = None
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    root = Path(args.runs)
    for seed in seeds:
        folder = root / ("seed" + str(seed))
        report = json.loads((folder / "report.json").read_text())
        if reference is None:
            reference = report["ids"]
        assert reference == report["ids"]
        sampled = [dict(data["target_val"])[pid] for pid in reference["target_val"]]
        full = [p for _, p in data["target_val"]]
        subset = [graph(p) for p in sampled]
        all_graphs = [graph(p) for p in full]
        rows[seed] = {}
        for key, entry in report["results"].items():
            state = torch.load(folder / (key + ".pt"), map_location=device, weights_only=True)
            model = GraphVAE(
                state["width"],
                state["mode"],
                state["branch"],
                attr_mask=state.get("attr_mask", ()),
            ).to(device).eval()
            model.load_state_dict(state["vae"])
            check = errors(model, subset, sampled, device)
            # Pilot reports may lack joint_correct; compare shared keys only.
            shared = {k: check["metrics"][k] for k in entry["target_val"] if k in check["metrics"]}
            assert shared == {k: entry["target_val"][k] for k in shared}, (seed, key, shared, entry["target_val"])
            rows[seed][key] = dict(subset=check, full=errors(model, all_graphs, full, device))
        if "attention_both" in report["results"]:
            for name in ["cfm", "terminal", "terminal_bb"]:
                if name in report["results"]["attention_both"]:
                    rows[seed][name] = report["results"]["attention_both"][name]
    summary = {}
    for key in rows[seeds[0]]:
        def values(row):
            if "full" not in row:
                return {k: row[k] for k in ("mmd2", "action", "condition_exact", "template_accept")}
            m = row["full"]["metrics"]
            return dict(
                whole=m["whole"],
                aa=m["aa_correct"] / m["sites"],
                joint=m.get("joint_correct", m["aa_correct"]) / m["sites"],
                d_f1=m["d_f1"],
                n=m["n_correct"] / m["n"],
                c=m["c_correct"] / m["n"],
                pilot_whole=row["subset"]["metrics"]["whole"],
            )

        records = [values(row[key]) for row in rows.values()]
        summary[key] = {}
        for field in records[0]:
            v = [r[field] for r in records]
            summary[key][field] = [mean(v), stdev(v) if len(v) > 1 else 0.0]
    print(json.dumps(summary, indent=2))
    out = Path(args.out) if args.out else root / "diagnosis.json"
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(dict(rows=rows, summary=summary), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
