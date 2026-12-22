"""Dataset for common-v2 aligned peptide annotations."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


def load_vocab(directory: str | Path, name: str) -> dict[str, int]:
    return json.loads((Path(directory) / name).read_text(encoding="utf-8"))


class PeptideDataset(Dataset):
    def __init__(
        self,
        path: str | Path,
        vocab_dir: str | Path,
        split: str | None = None,
        max_length: int = 64,
    ) -> None:
        rows = [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]
        self.rows = [row for row in rows if split is None or row.get("split") == split]
        self.max_length = max_length
        self.aa_vocab = load_vocab(vocab_dir, "aa_vocab.json")
        self.mod_vocab = load_vocab(vocab_dir, "mod_vocab.json")
        self.stereo_vocab = load_vocab(vocab_dir, "stereo_vocab.json")
        self.n_vocab = load_vocab(vocab_dir, "n_term_vocab.json")
        self.c_vocab = load_vocab(vocab_dir, "c_term_vocab.json")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        length = min(int(row["length"]), self.max_length)

        def aligned(values: list[str], vocab: dict[str, int]) -> torch.Tensor:
            ids = [vocab[value] for value in values[:length]]
            ids.extend([vocab["PAD"]] * (self.max_length - length))
            return torch.tensor(ids, dtype=torch.long)

        mask = torch.zeros(self.max_length, dtype=torch.bool)
        mask[:length] = True
        return {
            "aa_ids": aligned(list(row["sequence"]), self.aa_vocab),
            "mod_ids": aligned(row["mods"], self.mod_vocab),
            "stereo_ids": aligned(row["stereo"], self.stereo_vocab),
            "attention_mask": mask,
            "n_term_id": torch.tensor(self.n_vocab[row["n_term"]], dtype=torch.long),
            "c_term_id": torch.tensor(self.c_vocab[row["c_term"]], dtype=torch.long),
            "peptide_id": row["peptide_id"],
        }
