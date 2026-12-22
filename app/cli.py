"""Command-line entry for generation, reconstruction, metrics, and the web demo."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = PROJECT / "generation"
for path in (PROJECT, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from app.generator import PeptideGenerator
from app.properties import peptide_from_record
from graphs import CAP


def build_parser():
    parser = argparse.ArgumentParser(prog="bb-amp-generator", description="修饰肽生成、重建、校验与展示")
    sub = parser.add_subparsers(dest="cmd", required=True)

    gen = sub.add_parser("generate", help="按四维条件生成修饰肽")
    gen.add_argument("--c-amidation", action="store_true")
    gen.add_argument("--has-d", action="store_true")
    gen.add_argument("--n-term", default="NONE", choices=CAP)
    gen.add_argument("--seq", action="append", default=None, help="天然肽序列，可重复。填写后不再抽样")
    gen.add_argument("--from-noise", action="store_true", help="先从噪声生成天然肽，再按条件修饰")
    gen.add_argument("--length", type=int, default=None, help="从噪声生成时指定天然肽长度，范围 5 到 30")
    gen.add_argument("--count", type=int, default=8)
    gen.add_argument("--seed", type=int, default=17)
    gen.add_argument("--device", default="auto")
    gen.add_argument("--json", action="store_true")

    pred = sub.add_parser("predict", help="把肽转成序列向量并运行性质预测")
    pred.add_argument("--seq", required=True)
    pred.add_argument("--d-sites", default="", help="逗号分隔的 0-based D 位点")
    pred.add_argument("--n-term", default="NONE", choices=CAP)
    pred.add_argument("--c-amidation", action="store_true")

    rec = sub.add_parser("reconstruct", help="编码并重建一条肽记录")
    rec.add_argument("--seq", required=True)
    rec.add_argument("--d-sites", default="", help="逗号分隔的 0-based D 位点")
    rec.add_argument("--n-term", default="NONE", choices=CAP)
    rec.add_argument("--c-amidation", action="store_true")
    rec.add_argument("--device", default="auto")

    met = sub.add_parser("metrics", help="打印当前保留方法的冻结指标")
    met.add_argument("--device", default="cpu")

    serve = sub.add_parser("serve", help="启动 Web 展示")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--device", default="auto")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "serve":
        from app.web import serve

        serve(args.host, args.port, args.device)
        return
    if args.cmd == "predict":
        from app.predictors import score_records

        sites = [int(x) for x in args.d_sites.split(",") if x.strip()]
        peptide = peptide_from_record(args.seq, sites, args.n_term, args.c_amidation)
        packed = dict(sequence=peptide.seq, d_sites=list(peptide.d), n_term=args.n_term, c_amidation=bool(args.c_amidation))
        print(json.dumps(score_records([packed])[0], indent=2, ensure_ascii=False))
        return
    model = PeptideGenerator(args.device)
    if args.cmd == "metrics":
        print(json.dumps(model.metrics(), indent=2, ensure_ascii=False))
        return
    if args.cmd == "reconstruct":
        sites = [int(x) for x in args.d_sites.split(",") if x.strip()]
        peptide = peptide_from_record(args.seq, sites, args.n_term, args.c_amidation)
        result = model.reconstruct(peptide)
        for key in ("input", "reconstruction"):
            if result.get(key) and result[key].get("structure"):
                result[key]["structure"].pop("svg", None)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.from_noise and args.seq:
        raise SystemExit("不能同时使用 --from-noise 和 --seq")
    result = model.generate(
        dict(c_amidation=args.c_amidation, has_d=args.has_d, n_term=args.n_term),
        n=args.count,
        seed=args.seed,
        sequences=args.seq,
        source_mode="noise" if args.from_noise else None,
        length=args.length,
    )
    if args.json:
        slim = dict(result)
        slim["samples"] = [_strip_svg(row) for row in result["samples"]]
        print(json.dumps(slim, indent=2, ensure_ascii=False))
        return
    print(
        f"method={result['method']} match={result['condition_exact']:.3f} "
        f"accept={result['template_accept']:.3f} action={result['action']:.4f}"
    )
    quality = result.get("quality")
    if quality:
        diversity = "—" if quality.get("diversity") is None else f"{quality['diversity']:.3f}"
        print(
            f"validity={quality['validity']:.3f} uniqueness={quality['uniqueness']:.3f} "
            f"novelty={quality['novelty']:.3f} diversity={diversity}"
        )
    for row in result["samples"]:
        generated = row["generated"]["display"] if row["generated"] else "INVALID"
        source = row["source"]["display"]
        flag = "match" if row["condition_match"] else "miss"
        print(f"{row['source_id']}  {source}  ->  {generated}  [{flag}]")


def _strip_svg(row):
    out = json.loads(json.dumps(row))
    for key in ("source", "generated"):
        if out.get(key) and out[key].get("structure"):
            out[key]["structure"].pop("svg", None)
    return out


if __name__ == "__main__":
    main()
