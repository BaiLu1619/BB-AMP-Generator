"""Sequence and template properties. These are not activity or MIC predictions."""
from __future__ import annotations

from chem_validate import _try_rdkit, sanitize_template, template_to_rwmol
from graphs import CAP, Peptide

KD = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2,
    "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5,
    "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
HYDROPHOBIC = set("AVILMFWYC")


def net_charge(peptide: Peptide) -> float:
    charge = 0.0
    if peptide.n == 0:
        charge += 1.0
    if peptide.c == 0:
        charge -= 1.0
    for aa in peptide.seq:
        if aa in "KR":
            charge += 1.0
        elif aa in "DE":
            charge -= 1.0
        elif aa == "H":
            charge += 0.1
    return round(charge, 2)


def describe(peptide: Peptide) -> dict:
    seq = peptide.seq
    gravy = sum(KD[aa] for aa in seq) / len(seq)
    aromatic = sum(aa in "FHWY" for aa in seq)
    return dict(
        length=len(seq),
        net_charge=net_charge(peptide),
        gravy=round(gravy, 3),
        hydrophobic_fraction=round(sum(aa in HYDROPHOBIC for aa in seq) / len(seq), 3),
        aromatic_count=aromatic,
        cysteine_count=seq.count("C"),
        d_sites=list(peptide.d),
        n_term=CAP[peptide.n],
        c_term="AMIDATION" if peptide.c else "NONE",
        condition=peptide.condition(),
        note="理化描述，不是抗菌活性或 MIC。",
    )


def structure_check(peptide: Peptide) -> dict:
    Chem = _try_rdkit()
    report = dict(template_ok=True, alphabet_ok=True)
    if Chem is None:
        report.update(rdkit=False, sanitize_ok=None, smiles=None, svg=None, reason="rdkit_unavailable")
        return report
    sanitized = sanitize_template(Chem, peptide)
    smiles = None
    svg = None
    formula = None
    mass = None
    if sanitized["ok"]:
        mol = template_to_rwmol(Chem, peptide)
        Chem.SanitizeMol(mol)
        smiles = Chem.MolToSmiles(mol)
        from rdkit.Chem import rdMolDescriptors

        formula = rdMolDescriptors.CalcMolFormula(mol)
        mass = round(float(rdMolDescriptors.CalcExactMolWt(mol)), 4)
        try:
            from rdkit.Chem.Draw import rdMolDraw2D

            drawer = rdMolDraw2D.MolDraw2DSVG(420, 280)
            drawer.DrawMolecule(mol)
            drawer.FinishDrawing()
            svg = drawer.GetDrawingText()
        except Exception:
            svg = None
    report.update(
        rdkit=True,
        sanitize_ok=bool(sanitized["ok"]),
        relaxed_ok=bool(sanitized["relaxed_ok"]),
        reason=sanitized["reason"],
        heavy_atoms=sanitized["heavy_atoms"],
        smiles=smiles,
        formula=formula,
        exact_mass=mass,
        svg=svg,
    )
    return report


def peptide_from_record(seq, d_sites=(), n_term="NONE", c_amidation=False) -> Peptide:
    seq = seq.strip().upper()
    n = CAP.index(n_term)
    sites = tuple(int(i) for i in d_sites)
    return Peptide(seq, sites, n, int(bool(c_amidation)))


def record_of(peptide: Peptide) -> dict:
    return dict(
        sequence=peptide.seq,
        d_sites=list(peptide.d),
        n_term=CAP[peptide.n],
        c_term="AMIDATION" if peptide.c else "NONE",
        condition=peptide.condition(),
        display=_display(peptide),
    )


def _display(peptide: Peptide) -> str:
    letters = []
    for i, aa in enumerate(peptide.seq):
        letters.append(("d" if i in peptide.d else "") + aa)
    prefix = {"NONE": "", "ACETYLATION": "Ac-"}.get(CAP[peptide.n], CAP[peptide.n][:3].title() + "-")
    suffix = "-NH2" if peptide.c else ""
    return prefix + "".join(letters) + suffix
