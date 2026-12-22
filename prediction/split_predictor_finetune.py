"""Homology-isolated splits for V020. Generation test IDs stay out."""
from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = HERE / "results" / "predictor_finetune"
TABLE = HERE / "results" / "prediction_data" / "qmap_peptide_prediction_table.csv"
MIC = Path("/home/pengshiyu/BB_AMP/data/raw/user_archive_complete_v1/抗菌肽课题数据/03_属性表征与证据数据/01_抗菌活性_MIC/qmap_mic_species.csv")
TARGET = PROJECT / "data/modified_peptides/target_common_modified_amp.jsonl"
AA = set("ACDEFGHIKLMNPQRSTVWY")
IDENTITY = 0.60
SEED = 17


def numeric_id(source_id: str) -> str | None:
    match = re.search(r"(\d+)$", str(source_id or ""))
    return match.group(1) if match else None


def eligible_sequence(sequence: str) -> str | None:
    text = (sequence or "").strip()
    upper = text.upper()
    if 1 <= len(upper) <= 64 and set(upper) <= AA:
        return upper
    return None


def identity(a: str, b: str) -> float:
    n, m = len(a), len(b)
    score = [[0] * (m + 1) for _ in range(n + 1)]
    trace = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0] = -i
        trace[i][0] = 1
    for j in range(1, m + 1):
        score[0][j] = -j
        trace[0][j] = 2
    for i, ca in enumerate(a, 1):
        for j, cb in enumerate(b, 1):
            diag = score[i - 1][j - 1] + (1 if ca == cb else -1)
            up = score[i - 1][j] - 1
            left = score[i][j - 1] - 1
            best = max(diag, up, left)
            score[i][j] = best
            trace[i][j] = 0 if best == diag else (1 if best == up else 2)
    i, j = n, m
    matches = aligned = 0
    while i > 0 or j > 0:
        step = trace[i][j]
        if step == 0:
            matches += int(a[i - 1] == b[j - 1])
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
        aligned += 1
    return matches / aligned if aligned else 0.0


def kmers(sequence: str, k: int = 3) -> set[str]:
    if len(sequence) < k:
        return {sequence}
    return {sequence[i:i + k] for i in range(len(sequence) - k + 1)}


def cluster(sequences: list[str]) -> list[int]:
    parent = list(range(len(sequences)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    buckets = defaultdict(list)
    for i, seq in enumerate(sequences):
        buckets[seq].append(i)
    unique = []
    for members in buckets.values():
        for other in members[1:]:
            union(members[0], other)
        unique.append(members[0])

    index = defaultdict(list)
    for i in unique:
        for token in kmers(sequences[i]):
            index[token].append(i)

    checked = set()
    for step, i in enumerate(unique, 1):
        candidates = set()
        seq = sequences[i]
        if len(seq) < 8:
            candidates.update(unique)
        else:
            for token in kmers(seq):
                candidates.update(index[token])
        for j in candidates:
            if i >= j:
                continue
            pair = (i, j)
            if pair in checked:
                continue
            checked.add(pair)
            other = sequences[j]
            if min(len(seq), len(other)) / max(len(seq), len(other)) < IDENTITY:
                continue
            if identity(seq, other) >= IDENTITY:
                union(i, j)
        if step % 200 == 0:
            print(f"clustered {step}/{len(unique)} unique sequences, pairs {len(checked)}", flush=True)
    labels = [find(i) for i in range(len(sequences))]
    remap = {old: new for new, old in enumerate(sorted(set(labels)))}
    return [remap[label] for label in labels]


def assign_clusters(cluster_ids: list[int], seed: int = SEED) -> list[str]:
    groups = defaultdict(list)
    for i, cid in enumerate(cluster_ids):
        groups[cid].append(i)
    order = list(groups)
    rng = __import__("random").Random(seed)
    rng.shuffle(order)
    n = len(cluster_ids)
    train_target, val_target = int(0.70 * n), int(0.15 * n)
    split = [""] * n
    counts = {"train": 0, "val": 0, "test": 0}
    for cid in order:
        members = groups[cid]
        if counts["train"] < train_target:
            name = "train"
        elif counts["val"] < val_target:
            name = "val"
        else:
            name = "test"
        for i in members:
            split[i] = name
        counts[name] += len(members)
    return split


def generation_test_ids() -> set[str]:
    ids = set()
    with TARGET.open() as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("split") == "test":
                value = numeric_id(record.get("source_id"))
                if value:
                    ids.add(value)
    return ids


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
        if row["unique_structure"] != "1":
            continue
        sequence = eligible_sequence(row["sequence_raw"])
        if sequence is None:
            continue
        holdout = row["source_id"] in blocked
        if row["source_id"] in ecoli:
            tasks["ecoli_mic"].append(
                dict(
                    source_id=row["source_id"],
                    sequence=sequence,
                    raw_sequence=row["sequence_raw"],
                    has_d=int(any(c.islower() for c in row["sequence_raw"])),
                    amidated=int(bool(row["c_terminus_raw"])),
                    y=math.log10(ecoli[row["source_id"]]),
                    generation_test_holdout=int(holdout),
                )
            )
        if row["has_hc50"] == "1":
            value = float(row["hc50_consensus"])
            if math.isfinite(value) and value > 0:
                tasks["hc50"].append(
                    dict(
                        source_id=row["source_id"],
                        sequence=sequence,
                        raw_sequence=row["sequence_raw"],
                        has_d=int(any(c.islower() for c in row["sequence_raw"])),
                        amidated=int(bool(row["c_terminus_raw"])),
                        y=math.log10(value),
                        generation_test_holdout=int(holdout),
                    )
                )
    return tasks


def split_task(rows: list[dict]) -> list[dict]:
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
        split_rows = split_task(rows)
        path = OUT / f"{name}_split.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(split_rows[0]))
            writer.writeheader()
            writer.writerows(split_rows)
        counts = defaultdict(int)
        clusters = defaultdict(set)
        for row in split_rows:
            counts[row["split"]] += 1
            if row["split"] != "generation_test_holdout":
                clusters[row["split"]].add(row["cluster_id"])
        overlap = (clusters["train"] & clusters["val"]) | (clusters["train"] & clusters["test"]) | (clusters["val"] & clusters["test"])
        summary[name] = dict(counts=dict(counts), n_clusters={k: len(v) for k, v in clusters.items()}, cluster_overlap=len(overlap))
    (OUT / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
