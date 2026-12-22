"""Load the retained encoder and flow, then generate, reconstruct, and score peptides."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = PROJECT / "generation"
for path in (PROJECT, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from app.predictors import score_records
from app.properties import describe, record_of, structure_check
from app.quality import natural_quality
from audit_latent import encode_rep, load_rep
from device_util import resolve_device
from flow import Velocity, integrate
from graphs import CAP, Peptide, read_records
from model import flatten, unpack
from generation_stage import EVAL_STEPS, batched_predict, rep_predict

RUNS = ROOT / "results"
MANIFEST = HERE / "manifest.json"


def load_manifest():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return dict(
        method="rep004_cfm",
        encoder="models/encoder.pt",
        flow="models/flow.pt",
        flow_seed=18,
        eval_steps=EVAL_STEPS,
        reconstruction_official=0.9953,
        condition_exact=0.811,
        template_accept=0.994,
        bb_in_main_method=False,
    )


class PeptideGenerator:
    def __init__(self, device="auto"):
        self.device = resolve_device(device)
        self.manifest = load_manifest()
        encoder = Path(self.manifest["encoder"])
        flow_path = Path(self.manifest["flow"])
        if not encoder.is_absolute():
            encoder = PROJECT / encoder
        if not flow_path.is_absolute():
            flow_path = PROJECT / flow_path
        self.encoder, self.vocabs, self.peptide_batch = load_rep(encoder, self.device)
        self.flow = Velocity().to(self.device).eval()
        self.flow.load_state_dict(torch.load(flow_path, map_location=self.device, weights_only=True))
        records, _ = read_records()
        self.sources = records["source_val"]
        peptides = [p for _, p in self.sources]
        self.source_codes = flatten(encode_rep(self.encoder, peptides, self.vocabs, self.peptide_batch, self.device)).to(
            self.device
        )
        self.steps = int(self.manifest.get("eval_steps", EVAL_STEPS))
        self._natural = None
        self._natural_refs = None

    def metrics(self):
        data = dict(self.manifest)
        data["device"] = str(self.device)
        data["n_source_val"] = len(self.sources)
        data["claims"] = dict(
            reconstruction="官方 REP-004 整肽重建率 99.53%。",
            generation="验证集条件匹配与模板合法率来自冻结的三种子均值。",
            activity="性质预测读取氨基酸序列向量，输出抗菌活性、溶血性、细胞毒性、溶解性、稳定性、MIC 和 HC50 的模型分数，不是实测值。",
            bb="主方法包含终点分布项与路径动作项。",
        )
        return data

    def reconstruct(self, peptide: Peptide) -> dict:
        z = encode_rep(self.encoder, [peptide], self.vocabs, self.peptide_batch, self.device).to(self.device)
        decoded = rep_predict(self.encoder, z, self.vocabs)[0]
        packed_input = self._pack(peptide)
        packed_recon = None if decoded is None else self._pack(decoded)
        scored = score_records([packed_input] + ([packed_recon] if packed_recon else []))
        packed_input.update(scored[0])
        if packed_recon:
            packed_recon.update(scored[1])
        return dict(
            input=packed_input,
            reconstruction=packed_recon,
            exact=decoded == peptide,
        )

    def generate(self, condition, n=8, seed=17, source_ids=None, sequences=None, source_mode=None, length=None):
        condition = self._condition(condition)
        mode = source_mode or ("input" if sequences else "val")
        if mode not in {"noise", "input", "val"}:
            raise ValueError("source_mode 只能是 noise、input 或 val")
        if mode == "input" and not sequences:
            raise ValueError("请输入至少一条天然肽序列")
        if mode == "noise":
            generated_seqs = self._natural_from_noise(n, seed, length)
            sources = self._natural_peptides(generated_seqs)
            labels = [("natural", peptide) for peptide in sources]
            src = flatten(encode_rep(self.encoder, sources, self.vocabs, self.peptide_batch, self.device)).to(self.device)
        elif mode == "input" or sequences:
            sources = self._natural_peptides(sequences)
            if condition == [0, 0, 0, 0]:
                labels = [("input", peptide) for peptide in sources]
                src = None
            else:
                src, labels = self._repeat_sources(sources, n, seed)
        else:
            generator = torch.Generator(device="cpu").manual_seed(int(seed))
            if source_ids:
                lookup = {pid: i for i, (pid, _) in enumerate(self.sources)}
                index = [lookup[pid] for pid in source_ids]
            else:
                index = torch.randint(len(self.sources), (int(n),), generator=generator).tolist()
            src = self.source_codes[index]
            labels = [self.sources[i] for i in index]
        if condition == [0, 0, 0, 0]:
            rows = [self._row(pid, source, source, condition) for pid, source in labels]
            return self._finish(
                rows,
                condition,
                seed,
                action=0.0,
                method="natural" if mode == "noise" else "natural_identity",
                quality=True,
            )
        cond = torch.tensor([condition] * len(labels), dtype=torch.float, device=self.device)
        with torch.no_grad():
            end, action = integrate(self.flow, src, cond, self.steps)
        decoded = batched_predict(lambda z: rep_predict(self.encoder, z, self.vocabs), unpack(end))
        rows = [self._row(pid, source, peptide, condition) for (pid, source), peptide in zip(labels, decoded)]
        method = "natural_then_modify" if mode == "noise" else self.manifest["method"]
        return self._finish(rows, condition, seed, action=float(action), method=method)

    def _natural_from_noise(self, n, seed, length=None):
        if self._natural is None:
            from generation.natural import NaturalPeptideGenerator

            self._natural = NaturalPeptideGenerator(self.device)
        return self._natural.generate(n=n, seed=seed, length=length)

    def _reference_sequences(self):
        if self._natural_refs is None:
            import csv
            import json

            refs = {peptide.seq for _, peptide in self.sources}
            source_path = PROJECT / "data/modified_peptides/source_natural_amp.jsonl"
            if source_path.exists():
                for line in source_path.open():
                    refs.add(json.loads(line)["sequence"])
            train_path = PROJECT / "generation" / "natural" / "data" / "sequences.csv"
            if train_path.exists():
                with train_path.open() as handle:
                    for row in csv.DictReader(handle):
                        refs.add(str(row["Sequence"]).strip())
            self._natural_refs = refs
        return self._natural_refs

    def _row(self, pid, source, peptide, condition):
        item = dict(source_id=pid, source=self._pack(source), requested_condition=condition)
        if peptide is None:
            item.update(generated=None, template_ok=False, condition_match=False)
        else:
            packed = self._pack(peptide)
            item.update(
                generated=packed,
                template_ok=True,
                condition_match=peptide.condition() == condition,
            )
        return item

    def _finish(self, rows, condition, seed, action, method, quality=False):
        generated = [row["generated"] for row in rows if row.get("generated")]
        if generated:
            scored = score_records(generated)
            score_iter = iter(scored)
            for row in rows:
                if row.get("generated"):
                    row["generated"].update(next(score_iter))
        matched = sum(bool(row["condition_match"]) for row in rows)
        accepted = sum(bool(row["template_ok"]) for row in rows)
        result = dict(
            method=method,
            condition=condition,
            n=len(rows),
            seed=int(seed),
            action=float(action),
            condition_exact=matched / len(rows) if rows else 0.0,
            template_accept=accepted / len(rows) if rows else 0.0,
            samples=rows,
        )
        if quality:
            result["quality"] = natural_quality(rows, self._reference_sequences())
        return result

    def _pack(self, peptide: Peptide) -> dict:
        packed = record_of(peptide)
        packed["properties"] = describe(peptide)
        packed["structure"] = structure_check(peptide)
        return packed

    @staticmethod
    def _condition(condition):
        if isinstance(condition, dict):
            n_term = condition.get("n_term", "NONE")
            n = CAP.index(n_term) if isinstance(n_term, str) else int(n_term)
            values = [
                int(bool(condition.get("c_amidation", False))),
                int(bool(condition.get("has_d", False))),
                int(n == 1),
                int(n > 1),
            ]
        else:
            values = [int(x) for x in condition]
        if len(values) != 4 or any(v not in (0, 1) for v in values):
            raise ValueError("condition must be four bits")
        if values[2] and values[3]:
            raise ValueError("乙酰化和长链酰化不能同时指定")
        return values

    @staticmethod
    def _natural_peptides(sequences):
        if isinstance(sequences, str):
            sequences = sequences.splitlines()
        peptides = []
        for raw in sequences:
            seq = "".join(str(raw).split()).upper()
            if not seq:
                continue
            try:
                peptides.append(Peptide(seq))
            except ValueError as exc:
                raise ValueError(f"{seq[:32]} 需要是 1–64 个标准氨基酸，且不含修饰") from exc
        if not peptides:
            raise ValueError("请输入至少一条天然肽序列")
        if len(peptides) > 16:
            raise ValueError("一次最多 16 条序列")
        return peptides

    def _repeat_sources(self, sources, n, seed):
        """One input sequence has one deterministic path. Extra copies start nearby."""
        count = max(1, min(int(n), 16))
        base = flatten(encode_rep(self.encoder, sources, self.vocabs, self.peptide_batch, self.device)).to(self.device)
        if count == 1:
            return base, [("input", peptide) for peptide in sources]
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        pieces, labels = [], []
        for row, peptide in enumerate(sources):
            origin = base[row:row + 1]
            noise = torch.randn((count, origin.shape[1]), generator=generator).to(self.device)
            noise = noise * (0.15 * origin.std())
            noise[0] = 0
            pieces.append(origin.repeat(count, 1) + noise)
            labels.extend([("input", peptide)] * count)
        return torch.cat(pieces), labels
