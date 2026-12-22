"""Batch quality metrics for generated natural peptides. Not activity."""
from __future__ import annotations

AA = set("ACDEFGHIKLMNPQRSTVWY")


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def _diversity(sequences):
    if len(sequences) < 2:
        return None
    scores = []
    for i, left in enumerate(sequences):
        for right in sequences[i + 1 :]:
            denom = max(len(left), len(right), 1)
            scores.append(_levenshtein(left, right) / denom)
    return sum(scores) / len(scores)


def natural_quality(rows, reference):
    sequences = []
    valid = 0
    for row in rows:
        generated = row.get("generated") or {}
        seq = str(generated.get("sequence") or "")
        structure = generated.get("structure") or {}
        ok = (
            bool(seq)
            and set(seq) <= AA
            and 1 <= len(seq) <= 64
            and bool(row.get("template_ok"))
            and bool(structure.get("sanitize_ok"))
            and generated.get("condition") == [0, 0, 0, 0]
        )
        valid += int(ok)
        if seq:
            sequences.append(seq)
    unique = len(set(sequences))
    novel = sum(seq not in reference for seq in sequences)
    n = len(rows)
    lengths = [len(seq) for seq in sequences]
    return dict(
        n=n,
        validity=valid / n if n else 0.0,
        uniqueness=unique / len(sequences) if sequences else 0.0,
        novelty=novel / len(sequences) if sequences else 0.0,
        diversity=_diversity(sequences),
        unique=unique,
        novel=novel,
        valid=valid,
        length_min=min(lengths) if lengths else None,
        length_max=max(lengths) if lengths else None,
        note="这些是本批天然肽的生成质量，不是抗菌活性或 MIC。新颖性相对天然肽参考序列计算。",
    )
