"""Convert a generated peptide into a sequence vector for property models."""
from __future__ import annotations

import math

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: i for i, aa in enumerate(AA)}

# Eisenberg consensus hydrophobicity, used for hydrophobic moment.
EISENBERG = {
    "A": 0.62, "C": 0.29, "D": -0.90, "E": -0.74, "F": 1.19, "G": 0.48, "H": -0.40,
    "I": 1.38, "K": -1.50, "L": 1.06, "M": 0.64, "N": -0.78, "P": 0.12, "Q": -0.85,
    "R": -2.53, "S": -0.18, "T": -0.05, "V": 1.08, "W": 0.81, "Y": 0.26,
}
# Boman solubility, kcal/mol.
BOMAN = {
    "A": -0.54, "C": -1.13, "D": 3.64, "E": 3.63, "F": -2.20, "G": -0.01, "H": 1.16,
    "I": -2.46, "K": 2.80, "L": -2.19, "M": -1.48, "N": 1.64, "P": -0.22, "Q": 1.61,
    "R": 3.06, "S": 0.84, "T": 0.65, "V": -1.56, "W": -1.51, "Y": -0.68,
}
KD = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2,
    "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5,
    "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}


def sequence_of(record) -> str:
    if isinstance(record, str):
        return "".join(record.split()).upper()
    if hasattr(record, "seq"):
        return str(record.seq).upper()
    return str(record.get("sequence", "")).upper()


def amino_acid_composition(sequence: str) -> np.ndarray:
    vec = np.zeros(20, dtype=np.float32)
    if not sequence:
        return vec
    for aa in sequence:
        if aa in AA_INDEX:
            vec[AA_INDEX[aa]] += 1.0
    vec /= max(len(sequence), 1)
    return vec


def token_ids(sequence: str) -> list[int]:
    return [AA_INDEX[aa] for aa in sequence if aa in AA_INDEX]


def hydrophobic_moment(sequence: str, angle_deg: float = 100.0) -> float:
    if not sequence:
        return 0.0
    angle = math.radians(angle_deg)
    x = y = 0.0
    for i, aa in enumerate(sequence):
        hydro = EISENBERG.get(aa, 0.0)
        x += hydro * math.cos(i * angle)
        y += hydro * math.sin(i * angle)
    return math.sqrt(x * x + y * y) / len(sequence)


def boman_index(sequence: str) -> float:
    if not sequence:
        return 0.0
    return sum(BOMAN.get(aa, 0.0) for aa in sequence) / len(sequence)


def aliphatic_index(sequence: str) -> float:
    if not sequence:
        return 0.0
    n = len(sequence)
    ala = sequence.count("A") / n
    val = sequence.count("V") / n
    ile = sequence.count("I") / n
    leu = sequence.count("L") / n
    return 100.0 * (ala + 2.9 * val + 3.9 * (ile + leu))


def net_charge_from_sequence(sequence: str, amidated: bool = False) -> float:
    charge = 1.0  # free N-terminus; N-acyl is ignored in the sequence vector
    if not amidated:
        charge -= 1.0
    for aa in sequence:
        if aa in "KR":
            charge += 1.0
        elif aa in "DE":
            charge -= 1.0
        elif aa == "H":
            charge += 0.1
    return charge


def to_sequence_vector(record) -> dict:
    """Drop stereo and terminal chemistry, then encode the amino-acid sequence."""
    sequence = sequence_of(record)
    aac = amino_acid_composition(sequence)
    gravy = sum(KD.get(aa, 0.0) for aa in sequence) / max(len(sequence), 1)
    physchem = dict(
        length=len(sequence),
        net_charge=round(net_charge_from_sequence(sequence), 3),
        gravy=round(gravy, 3),
        hydrophobic_moment=round(hydrophobic_moment(sequence), 3),
        boman_index=round(boman_index(sequence), 3),
        aliphatic_index=round(aliphatic_index(sequence), 3),
        aromatic_fraction=round(sum(aa in "FWY" for aa in sequence) / max(len(sequence), 1), 3),
    )
    return dict(
        sequence=sequence,
        token_ids=token_ids(sequence),
        amino_acid_composition=aac.tolist(),
        physchem=physchem,
        input="sequence_vector",
        note="预测器读取氨基酸序列向量。D 型、酰胺化、乙酰化和长链酰化不进入该向量。",
    )
