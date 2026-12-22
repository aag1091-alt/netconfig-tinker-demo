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
import datetime
import hashlib
import re
from comparison import comparison
import json
from pathlib import Path

BASE_MODEL_NAME = "thinkingmachines/Inkling-2-Mini"


def release(api, repo, folder, scores=None, version=None):
    from huggingface_hub import ModelCard, CommitOperationAdd
    info = api.model_info(repo)
    if info.private or info.gated:
        raise ValueError("Only public releases can be syndicated")
    files = {f.rfilename for f in info.siblings}
    local = folder / "README.md"
    if local.exists():
        card = ModelCard(local.read_text("utf8"))
    elif "README.md" in files:
        card = ModelCard(Path(api.hf_hub_download(repo,"README.md",revision=info.sha)).read_text("utf8"))
    else:
        card = ModelCard("# "+repo.split("/")[1]+"\n")
    tags = list(card.data.tags or [])
    if set(tags + list(info.tags or [])) & {"netconfig-experimental","netconfig-retired","netconfig-prerelease"}:
        raise ValueError("Experimental or retired repository")
    weights = folder / "adapter_model.safetensors"
    digest = hashlib.sha256()
    for path in (weights,folder/"adapter_config.json"):
        with path.open("rb") as src:
            for block in iter(lambda:src.read(1024*1024),b""):
                digest.update(block)
    fingerprint = digest.hexdigest()
    version = version or "build-"+fingerprint[:12]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}",version):
        raise ValueError("Invalid version")
    prefix = "results/"+version+"/"
    manifest = prefix+"release.json"
    date = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    if manifest in files:
        old = json.loads(Path(api.hf_hub_download(repo,manifest,revision=info.sha)).read_bytes())
        if old["sha256"] != fingerprint:
            raise ValueError("Version already used for different weights")
        date = old["date"]
    card.data.tags = [t for t in tags if t != "netconfig-stable" and not t.startswith(("netconfig-version-","netconfig-release-"))] + [
        "netconfig-stable","netconfig-version-"+version,"netconfig-release-"+date]
    outputs = {"README.md":str(card).encode(),manifest:json.dumps(dict(date=date,sha256=fingerprint)).encode(),
               weights.name:weights, "adapter_config.json":folder/"adapter_config.json"}
    if scores is not None or (folder/"scores.json").is_file():
        outputs[prefix+"comparison.csv"] = comparison((scores or folder/"scores.json").read_bytes())
    api.create_commit(repo_id=repo,parent_commit=info.sha,commit_message="Release "+version,
        operations=[CommitOperationAdd(path_in_repo=k,path_or_fileobj=v) for k,v in outputs.items()])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="folder with the adapter files")
    ap.add_argument("--repo", required=True, help="HF repo id, e.g. you/your-model")
    ap.add_argument("--path-in-repo", default=None,
                    help="subfolder in the repo (default: repo root)")
    ap.add_argument("--version", help="Optional release label, defaults to a content fingerprint")
    ap.add_argument("--scores",type=Path,help="Saved aggregate scores.json outside the adapter directory")
    args = ap.parse_args()

    folder = Path(args.adapter)
    cfg_path = folder / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text())
    if not cfg.get("base_model_name_or_path"):
        cfg["base_model_name_or_path"] = BASE_MODEL_NAME
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"patched base_model_name_or_path -> {BASE_MODEL_NAME}")

    from huggingface_hub import HfApi

    managed = re.fullmatch(r"aag1091/netconfig-[a-z0-9_.-]+",args.repo,re.I) and not args.path_in_repo
    if managed:
        if re.search(r"experiment|smollm2-135m|preview|candidate|nightly|sandbox|(?:^|[-_.])(dev|beta|alpha|test|rc[0-9]*)(?:$|[-_.])",args.repo,re.I):
            ap.error("Use a checkpoint subfolder for experimental uploads")
        release(HfApi(),args.repo,folder,args.scores,args.version)
        return 0
    if args.version or args.scores:
        ap.error("Release options require a NetConfig root upload")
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
