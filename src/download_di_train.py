#!/usr/bin/env python3
"""Download TRAIN splits needed for v2.2 DI-style augmentation (never test splits)."""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import hf_hub_download

OUT = "$SLM_ROOT/di_train_src"
os.makedirs(OUT, exist_ok=True)

JOBS = [
    ("facebook/anli", "plain_text/train_r1-00000-of-00001.parquet"),
    ("facebook/anli", "plain_text/train_r2-00000-of-00001.parquet"),
    ("facebook/anli", "plain_text/train_r3-00000-of-00001.parquet"),
    ("openai/gsm8k", "main/train-00000-of-00001.parquet"),
    ("Rowan/hellaswag", "data/train-00000-of-00001.parquet"),
    ("allenai/winogrande", "winogrande_xl/train-00000-of-00001.parquet"),
    ("nvidia/When2Call", "train/when2call_train_sft.jsonl"),
]
for repo, fn in JOBS:
    try:
        p = hf_hub_download(repo, fn, repo_type="dataset")
        dst = os.path.join(OUT, repo.replace("/", "__") + "__" + fn.replace("/", "_"))
        if not os.path.exists(dst):
            os.symlink(p, dst)
        print("OK", repo, fn, flush=True)
    except Exception as e:
        print("FAIL", repo, fn, repr(e)[:200], flush=True)
print("DOWNLOADS_DONE", flush=True)
