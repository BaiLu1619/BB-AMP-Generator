"""Generate natural peptides from noise. Sequences only, no activity claim."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WEIGHTS = PROJECT / "models" / "natural"
SEQUENCES = HERE / "data" / "sequences.csv"
AA = set("ACDEFGHIKLMNPQRSTVWY")


class NaturalPeptideGenerator:
    def __init__(self, device):
        from .autoencoder import Autoencoder
        from .esm_decoder import CalibrationModel, decode_with_lm_head, load_lm_head
        from .flow_model import FlowMatchingTransformer

        self.device = device
        self.decode_with_lm_head = decode_with_lm_head
        self.autoencoder = Autoencoder().to(device).eval()
        self.autoencoder.load_state_dict(
            torch.load(WEIGHTS / "autoencoder.pt", map_location=device, weights_only=True)
        )
        checkpoint = torch.load(WEIGHTS / "flow.pt", map_location=device, weights_only=False)
        self.flow = FlowMatchingTransformer(**checkpoint["model_config"]).to(device).eval()
        self.flow.load_state_dict(checkpoint["model_state_dict"])
        self.calibration = CalibrationModel().to(device).eval()
        self.calibration.load_state_dict(
            torch.load(WEIGHTS / "calibration.pt", map_location=device, weights_only=True)
        )
        self.lm_head, _, self.aa_ids, _ = load_lm_head(device=device, freeze=True)
        self.max_len = int(checkpoint["model_config"]["max_len"])
        self.latent_dim = int(checkpoint["model_config"]["d_model"])
        self.lengths = self._load_lengths()

    def _load_lengths(self):
        lengths = []
        with SEQUENCES.open() as handle:
            for row in csv.DictReader(handle):
                seq = str(row["Sequence"]).strip()
                if 5 <= len(seq) <= self.max_len and set(seq) <= AA:
                    lengths.append(len(seq))
        if not lengths:
            raise RuntimeError("天然肽训练序列长度表为空")
        return lengths

    def generate(self, n=8, seed=17, steps=50, length=None):
        count = max(1, min(int(n), 16))
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        if length in (None, "", 0, "0"):
            picks = torch.randint(len(self.lengths), (count,), generator=generator).tolist()
            lengths = [self.lengths[i] for i in picks]
        else:
            wanted = int(length)
            if not 5 <= wanted <= self.max_len:
                raise ValueError(f"天然肽长度需要在 5 到 {self.max_len} 之间")
            lengths = [wanted] * count
        groups = defaultdict(list)
        for index, length in enumerate(lengths):
            groups[length].append(index)
        sequences = [None] * count
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        with torch.no_grad():
            for length, index in groups.items():
                latent = self._sample_heun(len(index), length, steps)
                embeddings = self.autoencoder.decoder(latent)
                mask = torch.ones(len(index), length + 2, device=self.device)
                decoded = self.decode_with_lm_head(
                    embeddings,
                    mask,
                    self.lm_head,
                    self.aa_ids,
                    calibration_model=self.calibration,
                    temperature=1.0,
                )
                for slot, seq in zip(index, decoded):
                    sequences[slot] = seq
        cleaned = []
        for seq in sequences:
            text = "".join(str(seq).split()).upper()
            if not text or set(text) - AA or not 1 <= len(text) <= 64:
                raise RuntimeError(f"天然肽解码失败: {seq!r}")
            cleaned.append(text)
        return cleaned

    def _sample_heun(self, n, length, steps):
        hidden = torch.randn(n, length + 2, self.latent_dim, device=self.device)
        dt = 1.0 / float(steps)
        for step in range(int(steps)):
            t0 = torch.full((n,), step * dt, device=self.device)
            v0 = self.flow(H_t=hidden, t=t0, condition=None)
            guess = hidden + dt * v0
            t1 = torch.full((n,), (step + 1) * dt, device=self.device)
            v1 = self.flow(H_t=guess, t=t1, condition=None)
            hidden = hidden + 0.5 * dt * (v0 + v1)
        return hidden
