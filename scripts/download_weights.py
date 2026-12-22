#!/usr/bin/env python3
"""Download the MIC/HC50 checkpoints used by the web demo."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = os.environ.get("BB_AMP_HF_REPO", "BaiLu1619/bb-amp-weights")
DEMO_FILES = {
    "v023/ecoli_mic_sequence_finetune.pt": "ecoli_mic_sequence_finetune.pt",
    "v023/hc50_sequence_finetune.pt": "hc50_sequence_finetune.pt",
}


def main():
    parser = argparse.ArgumentParser(description="Download BB-AMP-Generator demo MIC/HC50 checkpoints from Hugging Face")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face repo id")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download

    model_dir = ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for remote_name, local_name in DEMO_FILES.items():
        target = model_dir / local_name
        if target.exists() and target.stat().st_size > 0:
            print(f"exists {target}")
            continue
        print(f"download {remote_name}")
        cached = hf_hub_download(repo_id=args.repo, filename=remote_name)
        target.write_bytes(Path(cached).read_bytes())
        print(f"saved {target}")


if __name__ == "__main__":
    main()
