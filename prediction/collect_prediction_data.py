"""Collect prediction tables already on disk. No model is fit."""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/home/pengshiyu/BB_AMP/data/raw/user_archive_complete_v1/抗菌肽课题数据")
PROJECT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results" / "prediction_data"
AA = set("ACDEFGHIKLMNPQRSTVWY")

QMAP_STRUCT = ROOT / "02_抗菌肽结构与功能域适配数据/QMAP_DBAASP派生数据/clean/qmap_structures.csv"
MIC_CSV = ROOT / "03_属性表征与证据数据/01_抗菌活性_MIC/qmap_mic_species.csv"
HC50_CSV = ROOT / "03_属性表征与证据数据/02_溶血_HC50/qmap_hc50.csv"
SPLIT_CSV = ROOT / "04_评价基准与划分参考/QMAP作者测试划分/qmap_author_test_membership.csv"
PEPLAND = ROOT / "03_属性表征与证据数据/03_溶解性二分类_PepLand_PeptideBERT/pepland_solubility.csv"
PEPBERT = ROOT / "03_属性表征与证据数据/03_溶解性二分类_PepLand_PeptideBERT/peptidebert_solubility.csv"
DRAMP_REVIEW = ROOT / "03_属性表征与证据数据/05_DRAMP属性注释待复核/dramp_annotation_review.csv"
DRAMP_ENTRIES = ROOT / "02_抗菌肽结构与功能域适配数据/DRAMP5.0/normalized/dramp_entries.csv"
CAMSOL = ROOT / "03_属性表征与证据数据/04_实测溶解度与析出指标_CamSol_PTM/measurements/compound_catalog.csv"
TARGET_JSONL = PROJECT / "data/modified_peptides/target_common_modified_amp.jsonl"
SOURCE_JSONL = PROJECT / "data/modified_peptides/source_natural_amp.jsonl"


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def dbaasp_numeric(source_id: str) -> str | None:
    match = re.search(r"(\d+)$", source_id or "")
    return match.group(1) if match else None


def standard_sequence(sequence: str) -> bool:
    text = (sequence or "").strip().upper()
    return bool(text) and set(text) <= AA and 1 <= len(text) <= 64


def finite(value: str) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    structures = {row["source_id"]: row for row in read_csv(QMAP_STRUCT)}
    mic_rows = read_csv(MIC_CSV)
    hc_rows = {row["source_id"]: row for row in read_csv(HC50_CSV)}
    splits = defaultdict(list)
    for row in read_csv(SPLIT_CSV):
        splits[row["qmap_source_id"]].append(row)

    mic_by_id = defaultdict(list)
    species_counts = Counter()
    for row in mic_rows:
        mic_by_id[row["source_id"]].append(row)
        species_counts[row["target_species_raw"]] += 1

    peptide_rows = []
    for source_id, structure in structures.items():
        mic = mic_by_id.get(source_id, [])
        hc = hc_rows.get(source_id)
        consensus = [finite(row["qmap_consensus_iqr_mean"]) for row in mic]
        consensus = [value for value in consensus if value is not None]
        split_rows = splits.get(source_id, [])
        author_splits = sorted({row["author_split"] for row in split_rows})
        sequence = structure["sequence_raw"]
        peptide_rows.append(
            dict(
                source_id=source_id,
                sequence_raw=sequence,
                sequence_length=len(sequence or ""),
                standard_alphabet_len_1_64=int(standard_sequence(sequence)),
                n_terminus_raw=structure.get("n_terminus_raw") or "",
                c_terminus_raw=structure.get("c_terminus_raw") or "",
                smiles_rdkit_distinct_count=structure.get("smiles_rdkit_distinct_count") or "",
                unique_structure=int(str(structure.get("smiles_rdkit_distinct_count") or "") == "1"),
                n_mic_species=len(mic),
                mic_consensus_min="" if not consensus else min(consensus),
                mic_consensus_median="" if not consensus else sorted(consensus)[len(consensus) // 2],
                has_mic=int(bool(mic)),
                has_hc50=int(hc is not None),
                hc50_consensus="" if hc is None else hc.get("qmap_consensus_iqr_mean", ""),
                author_splits=";".join(author_splits),
                n_author_splits=len(author_splits),
            )
        )

    write_csv(
        OUT / "qmap_peptide_prediction_table.csv",
        peptide_rows,
        list(peptide_rows[0]),
    )

    labeled = [row for row in peptide_rows if row["has_mic"] or row["has_hc50"]]
    joint = [row for row in peptide_rows if row["has_mic"] and row["has_hc50"]]
    unique_mic = [row for row in peptide_rows if row["has_mic"] and row["unique_structure"]]
    unique_joint = [row for row in joint if row["unique_structure"]]
    generator_ready_joint = [
        row for row in unique_joint if row["standard_alphabet_len_1_64"]
    ]

    split_summary = {}
    for split_id in sorted({row["author_split"] for rows in splits.values() for row in rows}):
        members = [source_id for source_id, rows in splits.items() if any(item["author_split"] == split_id for item in rows)]
        split_summary[split_id] = dict(
            entries=len(members),
            mic=sum(1 for source_id in members if source_id in mic_by_id),
            hc50=sum(1 for source_id in members if source_id in hc_rows),
            both=sum(1 for source_id in members if source_id in mic_by_id and source_id in hc_rows),
        )

    target = read_jsonl(TARGET_JSONL)
    source = read_jsonl(SOURCE_JSONL)
    qmap_sequences = defaultdict(list)
    for row in peptide_rows:
        qmap_sequences[(row["sequence_raw"] or "").upper()].append(row["source_id"])

    def overlap(records):
        id_hits = mic_hits = hc_hits = both_hits = seq_hits = unique_both = 0
        for record in records:
            numeric = dbaasp_numeric(str(record.get("source_id") or ""))
            sequence = (record.get("sequence") or "").upper()
            if numeric and numeric in structures:
                id_hits += 1
                mic_hits += int(numeric in mic_by_id)
                hc_hits += int(numeric in hc_rows)
                both = numeric in mic_by_id and numeric in hc_rows
                both_hits += int(both)
                unique_both += int(both and str(structures[numeric].get("smiles_rdkit_distinct_count") or "") == "1")
            if sequence in qmap_sequences:
                seq_hits += 1
        return dict(
            records=len(records),
            dbaasp_id_in_qmap=id_hits,
            sequence_in_qmap=seq_hits,
            id_with_mic=mic_hits,
            id_with_hc50=hc_hits,
            id_with_both=both_hits,
            unique_structure_with_both=unique_both,
        )

    pepland = read_csv(PEPLAND)
    pepbert = read_csv(PEPBERT)
    solubility_sequences = {row["sequence"].strip().upper() for row in pepland + pepbert}
    qmap_sol = sum(1 for row in peptide_rows if (row["sequence_raw"] or "").upper() in solubility_sequences)
    joint_sol = sum(1 for row in joint if (row["sequence_raw"] or "").upper() in solubility_sequences)

    dramp_review = read_csv(DRAMP_REVIEW)
    numeric_hemo = [
        row
        for row in dramp_review
        if row.get("annotation_kind") == "hemolysis"
        and row.get("review_status") == "quoted_numeric_candidate_not_verified"
    ]
    dramp_entries = {row["source_id"]: row for row in read_csv(DRAMP_ENTRIES)}
    camsol = read_csv(CAMSOL)

    board = dict(
        models_on_disk=dict(
            mic_predictor=False,
            hc50_predictor=False,
            solubility_predictor=False,
            note="BB_AMP checkpoints are structure reconstruction models. No MIC, HC50 or solubility predictor was found.",
        ),
        qmap=dict(
            entries=len(peptide_rows),
            mic_species_rows=len(mic_rows),
            mic_peptides=len(mic_by_id),
            hc50_peptides=len(hc_rows),
            joint_mic_hc50=len(joint),
            unique_structure_mic=len(unique_mic),
            unique_structure_joint=len(unique_joint),
            unique_structure_joint_standard_len_1_64=len(generator_ready_joint),
            labeled_peptides=len(labeled),
            top_mic_species=species_counts.most_common(8),
            author_splits=split_summary,
            author_split_rows=sum(len(rows) for rows in splits.values()),
            author_split_unique_ids=len(splits),
            author_split_ids_in_multiple_tests=sum(1 for rows in splits.values() if len({item["author_split"] for item in rows}) > 1),
            entries_absent_from_author_tests=sum(1 for row in peptide_rows if row["n_author_splits"] == 0),
            author_splits_are_overlapping_test_sets=True,
        ),
        generator_overlap=dict(
            target_modified=overlap(target),
            source_natural=overlap(source),
        ),
        solubility=dict(
            pepland_rows=len(pepland),
            peptidebert_rows=len(pepbert),
            qmap_sequence_overlap=qmap_sol,
            joint_mic_hc50_sequence_overlap=joint_sol,
            label_meaning="binary soluble/insoluble, not a concentration",
        ),
        hemolysis_cytotoxicity=dict(
            dramp_numeric_hemolysis_candidates=len(numeric_hemo),
            dramp_entries=len(dramp_entries),
            training_ready_assay_rows=0,
        ),
        camsol_ptm=dict(
            catalog_rows=len(camsol),
            note="32 designs, three parent peptides, not an AMP training set",
        ),
        limits=[
            "QMAP MIC and HC50 are aggregates, not assay rows.",
            "A peptide with several SMILES variants cannot receive one structure label.",
            "Solubility tables are classification snapshots and overlap each other.",
            "DRAMP numeric hemolysis candidates were not checked against papers.",
            "No property predictor is trained in this collection.",
            "QMAP author splits are five overlapping test sets, not a train/validation/test partition.",
        ],
    )
    (OUT / "prediction_board.json").write_text(json.dumps(board, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(board, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
