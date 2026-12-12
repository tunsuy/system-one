#!/usr/bin/env python3
"""Backup irreplaceable assets to HF PRIVATE repos (see docs/migration.md).

Repos (all private, never publish — contains gated datasets like HLE):
  <your-hf-user>/slm-di-work        dataset  <- di_work/ (DI suite raw data, ~17GB)
  <your-hf-user>/slm-prepared-data  dataset  <- prepared_v2 + prepared_v2*_aug
  <your-hf-user>/slm-checkpoints    model    <- intermediate weights / 4B products

Usage (local machine, after pullback data is retrieved):
  HF_TOKEN=... HF_ENDPOINT=https://hf-mirror.com python3 scripts/hf_backup.py \
      --data_root /path/to/pulled/data [--only di_work|prepared|checkpoints]

Uses upload_large_folder: resumable, multi-thread, safe to re-run.
Staging via hardlinks (no disk duplication); falls back to copy cross-device.
"""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, create_repo

REPOS = {
    "di_work": ("{user}/slm-di-work", "dataset", ["di_work"]),
    "prepared": ("{user}/slm-prepared-data", "dataset",
                 ["prepared_v2", "prepared_v2_aug", "prepared_v23_aug", "prepared_v24_aug"]),
    "checkpoints": ("{user}/slm-checkpoints", "model", ["weights"]),
}


def stage(root: Path, folders: list[str]) -> Path:
    staging = Path(tempfile.mkdtemp(prefix="hf_backup_"))
    for f in folders:
        src = root / f
        dst = staging / f
        for p in src.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            target = staging / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(p, target)
            except OSError:
                shutil.copy2(p, target)
    return staging


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="dir holding the pulled asset folders")
    ap.add_argument("--only", choices=list(REPOS), default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hf_user", default=os.environ.get("HF_USER", ""), required=not os.environ.get("HF_USER"))
    args = ap.parse_args()
    root = Path(args.data_root)
    api = HfApi()

    for key, (repo_tpl, repo_type, folders) in REPOS.items():
        repo_id = repo_tpl.format(user=args.hf_user)
        if args.only and key != args.only:
            continue
        present = [f for f in folders if (root / f).exists()]
        if not present:
            print(f"[skip] {key}: none of {folders} under {root}", flush=True)
            continue
        create_repo(repo_id, repo_type=repo_type, private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=(
            "# PRIVATE BACKUP\n\nContains gated/licensed upstream data (HLE etc).\n"
            "Never make public, never add collaborators.\n").encode(),
            path_in_repo="BACKUP_NOTICE.md", repo_id=repo_id, repo_type=repo_type)
        print(f"[repo] {repo_id} (private) ready", flush=True)
        staging = stage(root, present)
        try:
            api.upload_large_folder(repo_id=repo_id, repo_type=repo_type,
                                    folder_path=str(staging), num_workers=args.workers)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        print(f"[done] {key}", flush=True)
    print("HF_BACKUP_DONE")


if __name__ == "__main__":
    main()
