"""Validate heavy-atom templates against RDKit when available.

Natural uncapped L-peptides are compared to RDKit MolFromSequence.
All templates are also assembled into editable molecules and sanitized.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from graphs import AA, CAP, Peptide, graph, read_records

ELEMENT = "CNOS"


def _try_rdkit():
    try:
        from rdkit import Chem
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
        return Chem
    except Exception as exc:  # pragma: no cover - environment dependent
        return None


def template_to_rwmol(Chem, peptide: Peptide):
    atoms, owner, edges, residues, links = graph(peptide)
    mol = Chem.RWMol()
    index = []
    for element, aromatic, _stereo in atoms.tolist():
        atom = Chem.Atom(ELEMENT[element])
        atom.SetIsAromatic(bool(aromatic))
        index.append(mol.AddAtom(atom))
    seen = set()
    bond_map = {0: Chem.BondType.SINGLE, 1: Chem.BondType.DOUBLE, 2: Chem.BondType.AROMATIC}
    for src, dst, kind in edges.tolist():
        key = tuple(sorted((src, dst)))
        if key in seen:
            continue
        seen.add(key)
        mol.AddBond(index[src], index[dst], bond_map[int(kind)])
    # Histidine NE2 and tryptophan NE1 need one hydrogen before kekulization.
    # This matches MolFromSequence tautomer Cc1c[nH]cn1 / Cc1c[nH]c2ccccc12.
    # Heavy-atom features used by the GNN are unchanged.
    aromatic_n = []
    for residue, aa in enumerate(peptide.seq):
        if aa not in "HW":
            continue
        sites = [
            i for i, (element, aromatic, _stereo) in enumerate(atoms.tolist())
            if owner[i].item() == residue and element == 1 and aromatic == 1
        ]
        if aa == "H" and len(sites) == 2:
            aromatic_n.append(sites[1])
        elif aa == "W" and sites:
            aromatic_n.append(sites[0])
    for site in aromatic_n:
        mol.GetAtomWithIdx(index[site]).SetNumExplicitHs(1)
    return mol


def sanitize_template(Chem, peptide: Peptide) -> dict:
    mol = template_to_rwmol(Chem, peptide)
    strict_ok, strict_reason = True, None
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        strict_ok, strict_reason = False, str(exc).split("\n")[0][:200]
        # Rebuild and retry without kekulization; aromatic templates often fail here.
        mol = template_to_rwmol(Chem, peptide)
        try:
            Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
            relaxed_ok, relaxed_reason = True, None
        except Exception as exc2:
            relaxed_ok, relaxed_reason = False, str(exc2).split("\n")[0][:200]
        return dict(
            ok=False,
            relaxed_ok=relaxed_ok,
            reason=strict_reason,
            relaxed_reason=relaxed_reason,
            heavy_atoms=mol.GetNumAtoms(),
            bonds=mol.GetNumBonds(),
            residues=len(peptide.seq),
        )
    return dict(
        ok=True,
        relaxed_ok=True,
        reason=None,
        relaxed_reason=None,
        heavy_atoms=mol.GetNumAtoms(),
        bonds=mol.GetNumBonds(),
        residues=len(peptide.seq),
    )


def natural_reference(Chem, peptide: Peptide):
    """Compare uncapped natural L peptides to MolFromSequence heavy-atom counts."""
    if peptide.n or peptide.c or peptide.d or peptide.cyclic or peptide.ss:
        return None
    ref = Chem.MolFromSequence(peptide.seq)
    if ref is None:
        return dict(ok=False, reason="MolFromSequence_failed")
    tmpl = sanitize_template(Chem, peptide)
    ref_heavy = Chem.RemoveHs(ref).GetNumAtoms()
    count_ok = tmpl["heavy_atoms"] == ref_heavy
    return dict(
        ok=count_ok,
        template_heavy=tmpl["heavy_atoms"],
        rdkit_heavy=ref_heavy,
        delta=tmpl["heavy_atoms"] - ref_heavy,
        sanitize_ok=tmpl["ok"],
        relaxed_ok=tmpl["relaxed_ok"],
        reason=None if count_ok else (tmpl["reason"] or "atom_count_mismatch"),
    )


def audit_records(limit=None):
    Chem = _try_rdkit()
    if Chem is None:
        return dict(rdkit=False, error="rdkit_unavailable")
    data, _ = read_records()
    summary = {
        "rdkit": True,
        "sanitize": Counter(),
        "sanitize_relaxed": Counter(),
        "natural_atom_count": Counter(),
        "failures": [],
        "examples": {},
    }
    count = 0
    for key, records in sorted(data.items()):
        for pid, peptide in records:
            result = sanitize_template(Chem, peptide)
            summary["sanitize"]["ok" if result["ok"] else "fail"] += 1
            summary["sanitize_relaxed"]["ok" if result["relaxed_ok"] else "fail"] += 1
            if not result["ok"] and len(summary["failures"]) < 20:
                summary["failures"].append(dict(id=pid, split=key, **result))
            natural = natural_reference(Chem, peptide)
            if natural is not None:
                summary["natural_atom_count"]["ok" if natural["ok"] else "fail"] += 1
                if not natural["ok"] and "natural_fail" not in summary["examples"]:
                    summary["examples"]["natural_fail"] = dict(id=pid, seq=peptide.seq, **natural)
            count += 1
            if limit is not None and count >= limit:
                break
        if limit is not None and count >= limit:
            break
    # Canonical teaching example.
    example = Peptide("KWR", (1,), 1, 1)
    summary["examples"]["Ac_K_DTrp_R_NH2"] = sanitize_template(Chem, example)
    summary["examples"]["natural_AAA"] = natural_reference(Chem, Peptide("AAA"))
    summary["checked"] = count
    summary["sanitize"] = dict(summary["sanitize"])
    summary["sanitize_relaxed"] = dict(summary["sanitize_relaxed"])
    summary["natural_atom_count"] = dict(summary["natural_atom_count"])
    summary["note"] = (
        "Aromatic bonds are kept. Histidine NE2 and tryptophan NE1 receive one "
        "explicit hydrogen before SanitizeMol, matching the MolFromSequence tautomer. "
        "The heavy-atom graph consumed by the GNN is unchanged."
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/chem_validate.json")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    report = audit_records(args.limit)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
