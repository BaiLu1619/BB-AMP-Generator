"""MIC_HC50 homology splits on all standard-AA labeled peptides."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from split_predictor_finetune import (
    MIC,
    SEED,
    TABLE,
    cluster,
    eligible_sequence,
    generation_test_ids,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "mic_hc50"


def modification_features(row):
    raw = row["sequence_raw"]
    length = max(len(raw), 1)
    d_count = sum(ch.islower() for ch in raw)
    n_term = (row.get("n_terminus_raw") or "").strip().upper()
    c_term = (row.get("c_terminus_raw") or "").strip().upper()
    return dict(
        amidated=int(c_term in {"AMD", "AMIDATION", "NH2"}),
        acetylated=int(n_term in {"ACT", "ACETYLATION", "AC"}),
        has_d=int(d_count > 0),
        d_fraction=d_count / length,
    )


def load_tasks():
    table = list(csv.DictReader(TABLE.open()))
    ecoli = {}
    with MIC.open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["target_species_raw"] == "Escherichia coli":
                value = float(row["qmap_consensus_iqr_mean"])
                if math.isfinite(value) and value > 0:
                    ecoli[row["source_id"]] = value
    blocked = generation_test_ids()
    tasks = {"ecoli_mic": [], "hc50": []}
    for row in table:
        sequence = eligible_sequence(row["sequence_raw"])
        if sequence is None:
            continue
        features = modification_features(row)
        holdout = row["source_id"] in blocked
        base = dict(
            source_id=row["source_id"],
            sequence=sequence,
            raw_sequence=row["sequence_raw"],
            generation_test_holdout=int(holdout),
            **features,
        )
        if row["source_id"] in ecoli:
            tasks["ecoli_mic"].append(dict(base, y=math.log10(ecoli[row["source_id"]])))
        if row["has_hc50"] == "1":
            value = float(row["hc50_consensus"])
            if math.isfinite(value) and value > 0:
                tasks["hc50"].append(dict(base, y=math.log10(value)))
    return tasks


def assign_clusters(cluster_ids, seed=SEED):
    """Keep clusters intact and fill train/val/test by remaining deficit.

    The V020 sequential fill left the MIC test split empty because one
    homology cluster already contained most peptides. The largest cluster
    is placed in train, then remaining clusters are assigned to the split
    furthest below its 70/15/15 peptide target.
    """
    groups = defaultdict(list)
    for i, cid in enumerate(cluster_ids):
        groups[cid].append(i)
    n = len(cluster_ids)
    targets = {"train": 0.70 * n, "val": 0.15 * n, "test": 0.15 * n}
    counts = {"train": 0, "val": 0, "test": 0}
    split = [""] * n
    items = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    _, largest = items[0]
    for i in largest:
        split[i] = "train"
    counts["train"] += len(largest)
    rest = items[1:]
    rng = __import__("random").Random(seed)
    rng.shuffle(rest)
    for _, members in rest:
        name = max(
            ("train", "val", "test"),
            key=lambda split_name: (
                targets[split_name] - counts[split_name],
                {"test": 2, "val": 1, "train": 0}[split_name],
            ),
        )
        for i in members:
            split[i] = name
        counts[name] += len(members)
    return split


def split_task(rows):
    modeling = [row for row in rows if not row["generation_test_holdout"]]
    holdout = [row for row in rows if row["generation_test_holdout"]]
    labels = cluster([row["sequence"] for row in modeling])
    splits = assign_clusters(labels)
    out = []
    for row, cid, split in zip(modeling, labels, splits):
        item = dict(row)
        item["cluster_id"] = cid
        item["split"] = split
        out.append(item)
    for row in holdout:
        item = dict(row)
        item["cluster_id"] = -1
        item["split"] = "generation_test_holdout"
        out.append(item)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks()
    summary = {}
    for name, rows in tasks.items():
        print(name, "eligible", len(rows), flush=True)
        split_rows = split_task(rows)
        path = OUT / f"{name}_split.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(split_rows[0]))
            writer.writeheader()
            writer.writerows(split_rows)
        counts = defaultdict(int)
        clusters = defaultdict(set)
        mods = defaultdict(int)
        for row in split_rows:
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
        )
        print(name, summary[name], flush=True)
    (OUT / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
