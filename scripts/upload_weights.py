#!/usr/bin/env python3
"""Upload the MIC/HC50 checkpoints used by the web demo."""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, whoami

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
FILES = [
    ("ecoli_mic_sequence_finetune.pt", "v023/ecoli_mic_sequence_finetune.pt"),
    ("hc50_sequence_finetune.pt", "v023/hc50_sequence_finetune.pt"),
]
CARD = """---
license: other
tags:
- biology
- peptides
- esm
---

# BB-AMP-Generator MIC / HC50 checkpoints

These are the two ESM-2 650M fine-tunes used by the BB-AMP-Generator web demo.

- `v023/ecoli_mic_sequence_finetune.pt`
- `v023/hc50_sequence_finetune.pt`

Scores are model outputs, not measured MIC or HC50.
"""


def main():
    parser = argparse.ArgumentParser(description="Upload BB-AMP-Generator demo checkpoints to Hugging Face")
    parser.add_argument("--repo", default="", help="Repo id. Defaults to <username>/bb-amp-weights")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    info = whoami()
    username = info["name"]
    repo_id = args.repo or f"{username}/bb-amp-weights"
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=CARD.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )
    for local_name, remote_name in FILES:
        path = MODELS / local_name
        if not path.exists():
            raise SystemExit(f"missing {path}")
        print(f"upload {remote_name} ({path.stat().st_size / 1024**3:.2f} GB)")
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=remote_name,
            repo_id=repo_id,
            repo_type="model",
        )
    print(f"done https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
