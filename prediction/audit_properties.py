"""Read-only availability board for property records already on disk."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path("/home/pengshiyu/BB_AMP/data/raw/user_archive_complete_v1/抗菌肽课题数据")
QMAP_JSON = ROOT / "02_抗菌肽结构与功能域适配数据/QMAP_DBAASP派生数据/logs/qmap_quality_counts.json"
QMAP_STRUCT = ROOT / "02_抗菌肽结构与功能域适配数据/QMAP_DBAASP派生数据/clean/qmap_structures.csv"
MIC_CSV = ROOT / "03_属性表征与证据数据/01_抗菌活性_MIC/qmap_mic_species.csv"
HC50_CSV = ROOT / "03_属性表征与证据数据/02_溶血_HC50/qmap_hc50.csv"
DRAMP_JSON = ROOT / "02_抗菌肽结构与功能域适配数据/DRAMP5.0/quality_counts.json"
OUT = Path(__file__).resolve().parent / "results" / "multiobjective_metrics" / "property_board.json"


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def modified(row: dict) -> bool:
    n_term = (row.get("n_terminus_raw") or "").strip()
    c_term = (row.get("c_terminus_raw") or "").strip()
    bonds = (row.get("intrachain_bonds_json") or "").strip()
    return bool(n_term or c_term or bonds not in ("", "[]"))


def main():
    qmap = json.loads(QMAP_JSON.read_text())
    dramp = json.loads(DRAMP_JSON.read_text())
    structures = {row["source_id"]: row for row in read_csv(QMAP_STRUCT)}
    mic_rows = read_csv(MIC_CSV)
    hc_rows = read_csv(HC50_CSV)
    mic_ids = {row["source_id"] for row in mic_rows}
    hc_ids = {row["source_id"] for row in hc_rows}
    both = mic_ids & hc_ids
    both_modified = sum(1 for source_id in both if modified(structures[source_id]))
    all_modified = sum(1 for row in structures.values() if modified(row))
    board = dict(
        sources=dict(
            qmap="DBAASP v3 aggregates redistributed by QMAP. Species-level MIC and mammal HC50, not assay rows.",
            dramp="DRAMP 5.0 Figshare annotations. Numeric candidates were not verified against papers.",
        ),
        units=dict(mic="uM", hc50="uM", strain_filled=0, assay_conditions_filled=0, erythrocyte_source_filled=0),
        properties=[
            dict(
                name="MIC",
                records=len(mic_ids),
                species_rows=len(mic_rows),
                unit="uM",
                paired_with_hc50=len(both),
                assay_ready=False,
            ),
            dict(
                name="HC50",
                records=len(hc_ids),
                unit="uM",
                paired_with_mic=len(both),
                assay_ready=False,
            ),
            dict(
                name="Hemolysis",
                records=dramp["annotation_review"]["review_status_counts_by_kind"]["hemolysis"],
                quoted_numeric_candidates=dramp["annotation_review"]["hemolysis_reported_numeric_candidate_counts_by_endpoint"],
                assay_ready=False,
            ),
            dict(
                name="Cytotoxicity",
                records=dramp["annotation_review"]["review_status_counts_by_kind"]["cytotoxicity"],
                assay_ready=False,
            ),
            dict(name="Stability", records=None, note="no verified stability table in the inspected releases"),
            dict(name="Solubility", records=None, note="no paired solubility table beside MIC and HC50"),
        ],
        modifications=dict(
            qmap_entries=len(structures),
            qmap_any_terminal_or_bond=all_modified,
            qmap_n_terminus=qmap["entries_with_nterminal"],
            qmap_c_terminus=qmap["entries_with_cterminal"],
            qmap_bonds=qmap["entries_with_bond_annotations"],
            joint_mic_hc50=len(both),
            joint_any_terminal_or_bond=both_modified,
        ),
        joint=dict(
            qmap_entries=qmap["entries"],
            mic_and_hc50=len(both),
            mic_entries=len(mic_ids),
            hc50_entries=len(hc_ids),
            dramp_training_ready_assay_rows=dramp["annotation_review"]["training_ready_confirmed_assay_rows"],
            homology_isolation="not recomputed for these property tables",
            independent_test_set="not defined; QMAP values are aggregates, DRAMP assay rows are unconfirmed",
        ),
        anomalies=dict(
            mic_consensus_outside_min_max=qmap["mic_aggregate_consensus_outside_min_max"],
            hc50_consensus_outside_min_max=qmap["hc50_aggregate_consensus_outside_min_max"],
            mic_min_exceeds_max=qmap["mic_aggregate_min_exceeds_max"],
        ),
    )
    if len(both) != qmap["entries_with_both_endpoints"]:
        raise RuntimeError("recounted MIC-HC50 intersection differs from the quality log")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(board, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(board["joint"], indent=2, ensure_ascii=False))
    print(json.dumps(board["modifications"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
