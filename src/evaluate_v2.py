"""Evaluate a v2 decision model: accuracy / NLL / calibration / OOD / abstention.

Reports:
- ckpt_dev (in-domain) and test_ood (17 held-out upstream datasets)
- by question type (choice/noul/score) and option-count bucket
- ECE / MCE / Brier before and after per-category temperature scaling
  (temperatures fitted on temp_fit, never on the reported splits)
- risk-coverage curve + escalation-adjusted cost
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from model_v2 import DecisionModel  # noqa: E402
from train_v2 import branch_scores, collate, make_batches  # noqa: E402


def opt_bucket(n: int) -> str:
    if n <= 4:
        return "2-4"
    if n <= 9:
        return "5-9"
    if n <= 25:
        return "10-25"
    return "26+"


@torch.no_grad()
def collect_logits(model, rows, device, pad_id, cap, budget, amp):
    """Return per-decision logits (list of np arrays), targets, meta."""
    model.eval()
    batches = make_batches(rows, budget, cap, 0, 0, 32)
    logits, targets, meta = [], [], []
    for b in batches:
        c = collate(rows, b, cap, pad_id, 32)
        if c is None:
            continue
        ids, att, groups, dists = c
        scores = branch_scores(model, ids.to(device), att.to(device), amp=amp)
        off = 0
        for gi, g in enumerate(groups):
            s = scores[off:off + g].float().cpu().numpy()
            t = np.array(dists[gi][:g], dtype=np.float64)
            if t.sum() <= 0:
                off += g
                continue
            t = t / t.sum()
            logits.append(s)
            targets.append(t)
            r = rows[b[gi]]
            meta.append({"qtype": r["qtype"], "n_options": r["n_options"],
                         "upstream": r["upstream"]})
            off += g
    model.train()
    return logits, targets, meta


def evaluate_split(logits, targets, metas, temp_map=None, global_T=1.0):
    acc = nll = brier = 0.0
    confs, corrects = [], []
    by_type, by_bucket, by_upstream_bucket = {}, {}, {}
    n = 0
    for s, t, m in zip(logits, targets, metas):
        T = 1.0
        if temp_map:
            cat = f"{m['qtype']}:{opt_bucket(m['n_options'])}"
            T = temp_map.get(cat, temp_map.get(m["qtype"], global_T))
        else:
            T = global_T
        p = np.exp((s / T) - (s / T).max())
        p = p / p.sum()
        tgt = int(t.argmax())
        pred = int(p.argmax())
        ok = float(pred == tgt)
        acc += ok
        corrects.append(ok)
        confs.append(float(p[pred]))
        nll += float(-np.log(max(p[tgt], 1e-12)))
        brier += float(((p - t) ** 2).sum())
        n += 1
        for d, k in ((by_type, m["qtype"]), (by_bucket, opt_bucket(m["n_options"]))):
            d.setdefault(k, [0.0, 0])
            d[k][0] += ok
            d[k][1] += 1
        # upstream-stratified (fixes the disrpt-dominated OOD aggregate, see results.md)
        ub = f"{m.get('upstream', '?')}|{opt_bucket(m['n_options'])}"
        by_upstream_bucket.setdefault(ub, [0.0, 0])
        by_upstream_bucket[ub][0] += ok
        by_upstream_bucket[ub][1] += 1
    confs = np.array(confs)
    corrects = np.array(corrects)
    ece = mce = 0.0
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(confs, bins[1:-1], right=True), 0, 9)
    rel = []
    for b in range(10):
        msk = idx == b
        if msk.any():
            c, a = float(confs[msk].mean()), float(corrects[msk].mean())
            gap = abs(a - c)
            ece += msk.sum() / n * gap
            mce = max(mce, gap)
            rel.append({"bin": b, "n": int(msk.sum()), "conf": round(c, 4), "acc": round(a, 4)})
    # per-upstream aggregated accuracy, sorted by sample count desc
    by_up = {}
    for ub, v in by_upstream_bucket.items():
        up = ub.split("|")[0]
        by_up.setdefault(up, [0.0, 0])
        by_up[up][0] += v[0]
        by_up[up][1] += v[1]
    by_upstream = {k: [round(v[0] / v[1], 4), v[1]]
                   for k, v in sorted(by_up.items(), key=lambda kv: -kv[1][1])}
    # per-upstream×bucket detail (top 20 by count) for the OOD stratified view
    ub_detail = {k: [round(v[0] / v[1], 4), v[1]]
                 for k, v in sorted(by_upstream_bucket.items(), key=lambda kv: -kv[1][1])[:20]}
    return {
        "n": n,
        "acc": round(acc / max(n, 1), 4),
        "nll": round(nll / max(n, 1), 4),
        "brier": round(brier / max(n, 1), 4),
        "ece": round(ece, 4), "mce": round(mce, 4),
        "by_type": {k: [round(v[0] / v[1], 4), v[1]] for k, v in by_type.items()},
        "by_option_bucket": {k: [round(v[0] / v[1], 4), v[1]] for k, v in by_bucket.items()},
        "by_upstream": by_upstream,
        "by_upstream_bucket_top": ub_detail,
        "reliability": rel,
        "_confs": confs, "_corrects": corrects,
    }


def fit_temperatures(logits, targets, metas):
    """Per-category (qtype × option bucket) temperature by NLL minimisation on temp_fit."""
    cats = {}
    for s, t, m in zip(logits, targets, metas):
        cats.setdefault(f"{m['qtype']}:{opt_bucket(m['n_options'])}", []).append((s, t))
        cats.setdefault(m["qtype"], []).append((s, t))
    out = {}
    for cat, pairs in cats.items():
        best_T, best_nll = 1.0, 1e18
        for T in np.arange(0.5, 3.01, 0.05):
            nll = 0.0
            for s, t in pairs:
                z = s / T
                z = z - z.max()
                p = np.exp(z)
                p /= p.sum()
                nll += -np.log(max(float((p * t).sum()), 1e-12))
            if nll < best_nll:
                best_nll, best_T = nll, float(T)
        out[cat] = round(best_T, 3)
    return out


def risk_coverage(confs, corrects, cost_ratio=50.0):
    """Selective-prediction curve + escalation-adjusted cost."""
    order = np.argsort(-confs)
    c_sorted = confs[order]
    ok_sorted = corrects[order]
    pts = []
    n = len(confs)
    for cover in (1.0, 0.95, 0.9, 0.8, 0.7, 0.5):
        k = int(n * cover)
        if k == 0:
            continue
        err = 1.0 - ok_sorted[:k].mean()
        esc = 1.0 - cover
        cost = 1.0 + esc * (cost_ratio - 1.0) + cover * err * cost_ratio
        pts.append({"coverage": cover, "error": round(err, 4),
                    "escalate_rate": round(esc, 4),
                    "threshold": round(float(c_sorted[k - 1]), 4),
                    "norm_cost": round(float(cost) / cost_ratio, 4)})
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="$SLM_ROOT/runs/main_v2/best")
    ap.add_argument("--base", default="$SLM_ROOT/models/Qwen3.5-0.8B-Base")
    ap.add_argument("--data_dir", default="$SLM_ROOT/prepared_v2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--read_layer", type=int, default=16)
    ap.add_argument("--mode", default="full", choices=["full", "lora"])
    ap.add_argument("--sample_dev", type=int, default=4000)
    ap.add_argument("--sample_ood", type=int, default=6000)
    ap.add_argument("--sample_tempfit", type=int, default=6000)
    ap.add_argument("--token_budget", type=int, default=8192)
    ap.add_argument("--prefix_cap", type=int, default=3072)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = args.mode == "full"

    from transformers import AutoTokenizer
    import pyarrow.parquet as pq
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    lora_cfg = {"r": 64, "alpha": 128} if args.mode == "lora" else None
    dtype = torch.bfloat16 if args.mode == "lora" else torch.float32
    model = DecisionModel(args.base, read_layer=args.read_layer,
                          lora=lora_cfg, dtype=dtype).to(device)
    # load weights
    rd = Path(args.run)
    if (rd / "backbone_ft.pt").exists():
        sd = torch.load(rd / "backbone_ft.pt", map_location=device)
        missing, unexpected = model.model.load_state_dict(sd, strict=False)
        print(f"backbone loaded (missing={len(missing)} unexpected={len(unexpected)})", flush=True)
    elif (rd / "lora.pt").exists():
        sd = torch.load(rd / "lora.pt", map_location=device)
        model.model.load_state_dict(sd, strict=False)
        print("lora loaded", flush=True)
    model.head.load_state_dict(torch.load(rd / "head.pt", map_location=device))
    model.eval()

    def load(name, k):
        rows = pq.read_table(f"{args.data_dir}/{name}.parquet").to_pylist()
        return rows[:k] if k and k < len(rows) else rows

    dev = load("ckpt_dev", args.sample_dev)
    ood = load("test_ood", args.sample_ood)
    tfit = load("temp_fit", args.sample_tempfit)
    print(f"loaded dev={len(dev)} ood={len(ood)} temp_fit={len(tfit)}", flush=True)

    out = {"run": str(args.run), "mode": args.mode, "read_layer": args.read_layer}

    # ---- temperatures fitted on temp_fit only
    print("evaluating temp_fit for temperature fitting...", flush=True)
    tl, tt, tm = collect_logits(model, tfit, device, pad_id, args.prefix_cap,
                                args.token_budget, amp)
    temp_map = fit_temperatures(tl, tt, tm)
    out["temperatures"] = temp_map
    print("temperatures:", json.dumps(temp_map, indent=1), flush=True)

    for split, rows in (("in_domain", dev), ("ood", ood)):
        print(f"evaluating {split} ({len(rows)} rows)...", flush=True)
        lg, tg, mt = collect_logits(model, rows, device, pad_id, args.prefix_cap,
                                    args.token_budget, amp)
        raw = evaluate_split(lg, tg, mt)
        cal = evaluate_split(lg, tg, mt, temp_map=temp_map)
        confs, corrs = cal.pop("_confs"), cal.pop("_corrects")
        raw.pop("_confs", None); raw.pop("_corrects", None)
        out[split] = {"raw_T1": raw, "calibrated": cal,
                      "risk_coverage": risk_coverage(confs, corrs)}
        print(f"  {split}: acc={cal['acc']} nll={cal['nll']} "
              f"ECE {raw['ece']}->{cal['ece']}", flush=True)

    dest = args.out or str(rd.parent / "eval_report.json")
    Path(dest).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"\nreport -> {dest}", flush=True)


if __name__ == "__main__":
    main()
