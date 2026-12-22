"""Reassign MIC_HC50 splits from saved clusters. No reclustering and no model fitting."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from split_mic_hc50 import assign_clusters

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "mic_hc50"


def main():
    summary = {}
    for name in ("ecoli_mic", "hc50"):
        path = OUT / f"{name}_split.csv"
        rows = list(csv.DictReader(path.open()))
        modeling = [row for row in rows if row["split"] != "generation_test_holdout"]
        holdout = [row for row in rows if row["split"] == "generation_test_holdout"]
        splits = assign_clusters([int(row["cluster_id"]) for row in modeling])
        out = []
        for row, split in zip(modeling, splits):
            item = dict(row)
            item["split"] = split
            out.append(item)
        out.extend(holdout)
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)
        counts = defaultdict(int)
        clusters = defaultdict(set)
        mods = defaultdict(int)
        for row in out:
            counts[row["split"]] += 1
            if row["split"] != "generation_test_holdout":
                clusters[row["split"]].add(row["cluster_id"])
            mods["amidated"] += int(row["amidated"])
            mods["acetylated"] += int(row["acetylated"])
            mods["has_d"] += int(row["has_d"])
        overlap = (clusters["train"] & clusters["val"]) | (clusters["train"] & clusters["test"]) | (clusters["val"] & clusters["test"])
        summary[name] = dict(
            counts=dict(counts),
            n_clusters={k: len(v) for k, v in clusters.items()},
            cluster_overlap=len(overlap),
            modifications=dict(mods),
            reassigned_before_training=True,
        )
        if counts["test"] == 0 or counts["val"] == 0 or counts["train"] == 0:
            raise SystemExit(f"{name} still has an empty split: {dict(counts)}")
    (OUT / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
