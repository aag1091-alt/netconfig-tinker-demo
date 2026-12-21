#!/usr/bin/env python3
"""Publish a downloaded Tinker checkpoint as a Hugging Face model.

A finished Tinker checkpoint exports as a standard PEFT adapter:
  adapter_model.safetensors   (~1.48 GB for rank 32, all-linear)
  adapter_config.json

Before uploading, this script patches base_model_name_or_path in
adapter_config.json — Tinker's export can leave it empty, and PEFT
tooling needs it to load the adapter on top of the right base.
(The same patch Tinker's own push-to-HF helper applies.)

Usage:
    python publish_to_hf.py --adapter ./adapter --repo you/your-model
    # later checkpoints, same repo, as subfolders:
    python publish_to_hf.py --adapter ./adapter --repo you/your-model \
        --path-in-repo checkpoints/v2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE_MODEL_NAME = "thinkingmachines/Inkling-2-Mini"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="folder with the adapter files")
    ap.add_argument("--repo", required=True, help="HF repo id, e.g. you/your-model")
    ap.add_argument("--path-in-repo", default=None,
                    help="subfolder in the repo (default: repo root)")
    args = ap.parse_args()

    folder = Path(args.adapter)
    cfg_path = folder / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text())
    if not cfg.get("base_model_name_or_path"):
        cfg["base_model_name_or_path"] = BASE_MODEL_NAME
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"patched base_model_name_or_path -> {BASE_MODEL_NAME}")

    from huggingface_hub import HfApi

    HfApi().upload_folder(
        folder_path=str(folder),
        path_in_repo=args.path_in_repo,
        repo_id=args.repo,
        repo_type="model",
    )
    print(f"published: https://huggingface.co/{args.repo}")
    print("Now edit the model card: recipe, snapshot, bench scores — and caveats.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
