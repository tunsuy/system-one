"""Weight post-processing: pre-registered selection among candidates.

Candidates (all derived from ONE training run's snapshots):
  endpoint          : final step weights
  best              : lowest ckpt_dev NLL during training
  avg_last2         : mean(snapshot_75%, final)
  soup_all          : mean of all 4 snapshots + final
  base_blend_0.3    : 0.3 * base + 0.7 * final   (Sieve's released recipe)
  base_blend_0.5    : 0.5 * base + 0.5 * final

Selection rule (fixed BEFORE training, per Sieve/Karpo discipline):
  choose the candidate with lowest NLL on ckpt_dev. test_ood is NEVER used.

Averaging is done in fp32 on the saved (trainable) tensors only; frozen params
(norms/embeddings/DeltaNet conv) come from the base checkpoint unchanged.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))


def load_ft(run_dir: Path, name: str) -> dict | None:
    p = run_dir / name / "backbone_ft.pt"
    if not p.exists():
        p = run_dir / name / "lora.pt"
    if not p.exists():
        return None
    return {k: v.float().cpu() for k, v in torch.load(p, map_location="cpu").items()}


def load_head(run_dir: Path, name: str) -> dict | None:
    p = run_dir / name / "head.pt"
    if not p.exists():
        return None
    return {k: v.float().cpu() for k, v in torch.load(p, map_location="cpu").items()}


def average(sds: list[dict], weights: list[float] | None = None) -> dict:
    if weights is None:
        weights = [1.0 / len(sds)] * len(sds)
    keys = set.intersection(*[set(s.keys()) for s in sds])
    out = {}
    for k in keys:
        out[k] = sum(w * s[k] for w, s in zip(weights, sds))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="$SLM_ROOT/runs/main_v2")
    ap.add_argument("--base", default="$SLM_ROOT/models/Qwen3.5-0.8B-Base")
    ap.add_argument("--data_dir", default="$SLM_ROOT/prepared_v2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--read_layer", type=int, default=16)
    ap.add_argument("--mode", default="full")
    ap.add_argument("--sample_dev", type=int, default=4000)
    ap.add_argument("--token_budget", type=int, default=8192)
    ap.add_argument("--prefix_cap", type=int, default=3072)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = args.mode == "full"
    run = Path(args.run)
    dest = Path(args.out or (run / "postprocess.json"))

    snaps = sorted([p.name for p in run.iterdir() if p.is_dir() and p.name.startswith("snapshot_")],
                   key=lambda s: int(s.split("_")[1]))
    print("snapshots found:", snaps, flush=True)

    # base trainable-subset weights for blending
    from model_v2 import DecisionModel
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    ref = DecisionModel(args.base, read_layer=args.read_layer, dtype=torch.float32)
    ref_names = {n for n, _ in ref.model.named_parameters()}
    base_sd_full = {k: v.float().cpu() for k, v in ref.model.state_dict().items()}
    del ref

    # build candidates
    cands: dict[str, dict] = {}
    heads: dict[str, dict] = {}
    for name in snaps + ["final", "best"]:
        sd = load_ft(run, name)
        hd = load_head(run, name)
        if sd is None or hd is None:
            print(f"  skip {name} (missing files)", flush=True)
            continue
        cands[name] = sd
        heads[name] = hd

    if "final" in cands and len(snaps) >= 2:
        cands["avg_last2"] = average([cands[snaps[-1]], cands["final"]])
        heads["avg_last2"] = average([heads[snaps[-1]], heads["final"]])
    if len(cands) >= 3:
        pool = [cands[k] for k in snaps if k in cands] + ([cands["final"]] if "final" in cands else [])
        if pool:
            cands["soup_all"] = average(pool)
            heads["soup_all"] = average([heads[k] for k in list(cands.keys())
                                         if k in heads and (k in snaps or k == "final")])
    for alpha in (0.3, 0.5):
        if "final" in cands:
            keys = cands["final"].keys()
            blend = {}
            for k in keys:
                if k in base_sd_full:
                    blend[k] = alpha * base_sd_full[k] + (1 - alpha) * cands["final"][k]
                else:
                    blend[k] = cands["final"][k]
            cands[f"base_blend_{alpha}"] = blend
            heads[f"base_blend_{alpha}"] = heads["final"]

    print(f"candidates: {list(cands.keys())}", flush=True)

    # evaluate each on ckpt_dev ONLY (pre-registered rule)
    import pyarrow.parquet as pq
    from evaluate_v2 import collect_logits
    from model_v2 import DecisionModel as DM
    dev = pq.read_table(f"{args.data_dir}/ckpt_dev.parquet").to_pylist()[: args.sample_dev]

    model = DM(args.base, read_layer=args.read_layer, dtype=torch.float32).to(device)
    results = {}
    import numpy as np
    for name, sd in cands.items():
        missing, unexpected = model.model.load_state_dict(sd, strict=False)
        model.head.load_state_dict(heads[name])
        model.eval()
        lg, tg, mt = collect_logits(model, dev, device, pad_id, args.prefix_cap,
                                    args.token_budget, amp)
        nll = acc = 0.0
        for s, t in zip(lg, tg):
            z = s - s.max()
            p = np.exp(z); p /= p.sum()
            tgt = int(t.argmax())
            nll += -np.log(max(p[tgt], 1e-12))
            acc += float(p.argmax() == tgt)
        n = max(len(lg), 1)
        results[name] = {"ckpt_dev_nll": round(float(nll / n), 4),
                         "ckpt_dev_acc": round(float(acc / n), 4)}
        print(f"  {name:18s} nll={results[name]['ckpt_dev_nll']:.4f} "
              f"acc={results[name]['ckpt_dev_acc']:.4f}", flush=True)

    winner = min(results.items(), key=lambda kv: kv[1]["ckpt_dev_nll"])[0]
    out = {
        "selection_rule": "lowest ckpt_dev NLL among candidates; test_ood never consulted",
        "candidates": results,
        "winner": winner,
        "snapshots_used": snaps,
    }
    dest.write_text(json.dumps(out, indent=1))
    print(f"\nWINNER: {winner}  -> {dest}", flush=True)

    # persist winner weights for downstream use
    wd = run / "selected"
    wd.mkdir(exist_ok=True)
    torch.save(cands[winner], wd / "backbone_ft.pt")
    torch.save(heads[winner], wd / "head.pt")
    (wd / "model_config.json").write_text(json.dumps(
        {"read_layer": args.read_layer, "winner": winner, "mode": args.mode}, indent=1))
    print(f"selected weights saved -> {wd}", flush=True)


if __name__ == "__main__":
    main()
