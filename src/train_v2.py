"""v2 trainer: branch-mode training (route-3, M1-proven equivalent to fork serving).

- Data: prepared_v2 parquet (prefix_ids + option_ids per decision, soft targets)
- Each decision: n branches = [prefix + option_i], right-padded, pooled at last real token
- Loss: soft-target CE + 0.3 x multi-class Brier (Sieve recipe), decisions equally weighted
- DDP: torchrun --nproc_per_node=N (token-budget batches, length-grouped)
- Incremental train_log.json for the local dashboard
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).parent))
from model_v2 import DecisionModel  # noqa: E402

BRIER_W = 0.3
# v2.2: hard per-decision token ceiling for branch expansion (~130k tokens was
# the proven-safe worst case in v2.1 full-FT runs with grad-ckpt + AMP).
DECISION_TOKEN_CEIL = 130_000


def _eff_hi(n: int, pl: int, max_opt: int, max_opts: int, max_opts_hi: int) -> int:
    """Dynamic upper bound on subsample size, shrunk so n_eff*(prefix+opt) stays
    within the memory ceiling. Short prefixes (intent tasks) get big k; long
    prefixes stay at the v2.1 cap."""
    if max_opts_hi <= max_opts:
        return max_opts
    hi = min(n, max_opts_hi)
    hi = min(hi, max(max_opts, DECISION_TOKEN_CEIL // max(pl + max_opt, 1)))
    return max(max_opts, hi)


# ---------------------------------------------------------------- data
def load_rows(path: str):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def decision_cost(row, cap: int, max_opts: int = 32, max_opts_hi: int = 0) -> int:
    """Approx branch-mode token cost of one decision (option-capped).

    With dynamic hi cap, budget for the MIDPOINT between max_opts and the
    effective hi so batches stay within memory on average.
    """
    pl = min(len(row["prefix_ids"]), cap)
    n = row["n_options"]
    max_opt = max(row["option_lens"] or [1])
    if max_opts_hi > max_opts and n > max_opts:
        hi = _eff_hi(n, pl, max_opt, max_opts, max_opts_hi)
        eff = (max_opts + hi + 1) // 2
    else:
        eff = min(n, max_opts)
    return eff * (pl + max_opt)


def make_batches(rows, budget: int, cap: int, seed: int, epoch: int, max_opts: int = 32,
                 max_opts_hi: int = 0):
    """Length-grouped, token-budgeted batches of decisions (indices)."""
    import random
    idx = list(range(len(rows)))
    rng = random.Random(seed + epoch)
    rng.shuffle(idx)
    # sort within chunks for padding efficiency
    CH = 256
    ordered = []
    for s in range(0, len(idx), CH):
        chunk = idx[s:s + CH]
        chunk.sort(key=lambda i: decision_cost(rows[i], cap, max_opts, max_opts_hi))
        ordered.extend(chunk)
    batches, cur, cur_cost = [], [], 0
    for i in ordered:
        c = decision_cost(rows[i], cap, max_opts, max_opts_hi)
        if c > budget:            # single oversized decision gets its own batch
            if cur:
                batches.append(cur); cur, cur_cost = [], 0
            batches.append([i])
            continue
        if cur and cur_cost + c > budget:
            batches.append(cur); cur, cur_cost = [], 0
        cur.append(i); cur_cost += c
    if cur:
        batches.append(cur)
    rng.shuffle(batches)          # shuffle batch order, keep length grouping inside
    return batches


def collate(rows, batch_idx, cap: int, pad_id: int, max_opts: int = 32,
            max_opts_hi: int = 0, seed: int = 0):
    """Flatten decisions into padded branch rows; return tensors + group info.

    Decisions with > max_opts options get subsampled (target always kept) to
    bound per-forward branch count — also acts as option-set augmentation.
    v2.2: when max_opts_hi > max_opts, the subsample size is drawn per decision
    from [max_opts, eff_hi] so the head experiences LARGE option sets (fixes
    the CLINC150/BANKING77 >32-option collapse found via DI). eff_hi shrinks
    with prefix length to respect DECISION_TOKEN_CEIL. `seed` varies the draw
    per epoch.
    """
    import random as _random
    ids_list, groups, dists = [], [], []
    for di in batch_idx:
        r = rows[di]
        pre = r["prefix_ids"][-cap:] if len(r["prefix_ids"]) > cap else r["prefix_ids"]
        oids = r["option_ids"]
        dist = list(r["target_dist"])
        n0 = len(oids)
        if n0 > max_opts:
            hi = _eff_hi(n0, len(pre), max(r["option_lens"] or [1]),
                         max_opts, max_opts_hi)
            rng = _random.Random(di * 1_000_003 + seed)
            k = rng.randint(max_opts, hi) if hi > max_opts else max_opts
            tgt = r["target_idx"]
            others = [i for i in range(n0) if i != tgt]
            keep = sorted(rng.sample(others, k - 1) + [tgt])
            oids = [oids[i] for i in keep]
            dist = [dist[i] if i < len(dist) else 0.0 for i in keep]
        n = 0
        sel_dist = []
        for oi, o in enumerate(oids):
            if not o:
                continue
            ids_list.append(pre + o[-512:])
            sel_dist.append(dist[oi] if oi < len(dist) else 0.0)
            n += 1
        if n < 2:                       # degenerate after filtering
            ids_list = ids_list[: len(ids_list) - n]
            continue
        groups.append(n)
        s = sum(sel_dist) or 1.0
        dists.append([x / s for x in sel_dist])
    if not ids_list:
        return None
    T = max(len(x) for x in ids_list)
    input_ids = torch.full((len(ids_list), T), pad_id, dtype=torch.long)
    attn = torch.zeros((len(ids_list), T), dtype=torch.long)
    for i, x in enumerate(ids_list):
        input_ids[i, : len(x)] = torch.tensor(x)
        attn[i, : len(x)] = 1
    # NOTE: dists stays a ragged list-of-lists (n_options varies per decision);
    # group_loss converts per group.
    return input_ids, attn, groups, dists


def branch_scores(model_ddp, input_ids, attn, amp=False):
    """One batched forward; returns per-row score via head. amp=autocast bf16
    (required for full-FT mode: fp32 params + bf16 compute, Sieve recipe)."""
    m = model_ddp.module if isinstance(model_ddp, DDP) else model_ddp
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        out = m.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        last = attn.sum(1) - 1
        pooled = h[torch.arange(h.shape[0], device=h.device), last]
        return m.head(pooled.float())


def group_loss(scores, groups, dists, device):
    """soft-target CE + brier, per decision, equally weighted."""
    total = scores.new_zeros(())
    off = 0
    n_dec = 0
    for gi, g in enumerate(groups):
        if g < 2:
            off += g
            continue
        s = scores[off:off + g]
        t = torch.tensor(dists[gi][:g], dtype=torch.float32, device=scores.device)
        t = t / (t.sum() or 1.0)
        logp = F.log_softmax(s, dim=-1)
        ce = -(t * logp).sum()
        brier = ((torch.softmax(s, -1) - t) ** 2).sum()
        total = total + (ce + BRIER_W * brier)
        n_dec += 1
        off += g
    return total / max(n_dec, 1), n_dec


# ---------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(raw_model, val_rows, device, pad_id, cap, budget=24576, max_rows=400, amp=False,
             max_opts=32, max_opts_hi=0):
    raw_model.eval()
    rows = val_rows[:max_rows]
    batches = make_batches(rows, budget, cap, 0, 0, max_opts, max_opts_hi)
    correct = total = 0
    nll_sum = 0.0
    for b in batches:
        c = collate(rows, b, cap, pad_id, max_opts, max_opts_hi)
        if c is None:
            continue
        input_ids, attn, groups, dists = c
        scores = branch_scores(raw_model, input_ids.to(device), attn.to(device), amp=amp)
        off = 0
        for gi, g in enumerate(groups):
            s = scores[off:off + g]
            t = dists[gi][:g]
            tgt = max(range(len(t)), key=lambda i: t[i])
            pred = int(s.argmax())
            correct += int(pred == tgt); total += 1
            nll_sum += float(-F.log_softmax(s.float(), -1)[tgt])
            off += g
    raw_model.train()
    return correct / max(total, 1), nll_sum / max(total, 1)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="$SLM_ROOT/prepared_v2")
    ap.add_argument("--base", default="$SLM_ROOT/models/Qwen3.5-0.8B-Base")
    ap.add_argument("--out", default="$SLM_ROOT/runs/v2_pilot")
    ap.add_argument("--read_layer", type=int, default=16)
    ap.add_argument("--mode", default="lora", choices=["lora", "full"])
    ap.add_argument("--lr", type=float, default=0.0)          # 0 -> auto by mode
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--token_budget", type=int, default=24576)
    ap.add_argument("--prefix_cap", type=int, default=3072)
    ap.add_argument("--max_opts", type=int, default=32,
                    help="cap options per decision (subsample keeping target); "
                         "bounds memory for 200+ option rows")
    ap.add_argument("--max_opts_hi", type=int, default=0,
                    help="v2.2: dynamic cap upper bound; subsample size drawn "
                         "from [max_opts, min(n, max_opts_hi)] per decision so "
                         "the head sees large option sets (0 = disabled)")
    ap.add_argument("--augment", default="",
                    help="extra parquet(s) (comma-sep) merged into train rows")
    ap.add_argument("--augment_dev", default="",
                    help="extra parquet merged into val rows (monitoring)")
    ap.add_argument("--warmup_frac", type=float, default=0.03)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val_every", type=int, default=200)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--snapshots", type=int, default=4)
    ap.add_argument("--no_grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    # ---- distributed setup
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        rank, world, device = 0, 1, ("cuda" if torch.cuda.is_available() else "cpu")

    is_main = rank == 0
    torch.manual_seed(args.seed)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    if is_main:
        print(f"loading data from {args.data_dir}", flush=True)
    train_rows = load_rows(f"{args.data_dir}/train.parquet")
    val_rows = load_rows(f"{args.data_dir}/ckpt_dev.parquet")
    # v2.2: merge optional augmentation parquets (DI-train-style decisions)
    for path in filter(None, (p.strip() for p in args.augment.split(","))):
        aug = load_rows(path)
        train_rows.extend(aug)
        if is_main:
            print(f"augment train +{len(aug)} from {path}", flush=True)
    for path in filter(None, (p.strip() for p in args.augment_dev.split(","))):
        val_rows.extend(load_rows(path))
    if args.limit:
        train_rows = train_rows[: args.limit]
        val_rows = val_rows[: max(200, args.limit // 20)]
    if is_main:
        print(f"train={len(train_rows)} val={len(val_rows)} world={world}", flush=True)

    # ---- model
    lora_cfg = {"r": 64, "alpha": 128, "dropout": 0.0} if args.mode == "lora" else None
    dtype = torch.bfloat16 if args.mode == "lora" else torch.float32
    use_amp = args.mode == "full"     # Sieve recipe: fp32 master + bf16 compute
    model = DecisionModel(args.base, read_layer=args.read_layer,
                          lora=lora_cfg, dtype=dtype).to(device)
    model.train()                     # grad-ckpt requires train mode (v1 lesson)
    if not args.no_grad_ckpt:
        model.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    params = model.trainable_parameters()
    backbone_ps = [p for p in params if p is not None and not any(p is hp for hp in model.head.parameters())]
    lr_bb = args.lr or (2e-4 if args.mode == "lora" else 5e-6)
    opt = torch.optim.AdamW([
        {"params": backbone_ps, "lr": lr_bb},
        {"params": list(model.head.parameters()), "lr": args.head_lr},
    ], betas=(0.9, 0.95), weight_decay=0.01)

    ddp_model = DDP(model, device_ids=[int(os.environ["LOCAL_RANK"])],
                    find_unused_parameters=False) if ddp else model
    raw = ddp_model.module if ddp else ddp_model

    # ---- schedule
    batches0 = make_batches(train_rows, args.token_budget, args.prefix_cap, args.seed, 0,
                            args.max_opts, args.max_opts_hi)
    steps_per_epoch = math.ceil(len(batches0) / world)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(total_steps * args.warmup_frac))

    def lr_at(step):
        if step < warmup:
            return step / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))

    out = Path(args.out)
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
        (out / "run_config.json").write_text(json.dumps(vars(args), indent=1))
    log = []
    step = 0
    best_nll = 1e9
    t0 = time.time()
    tok_seen = 0

    def dump(status="running"):
        if not is_main:
            return
        (out / "train_log.json").write_text(json.dumps({
            "status": status, "step": step, "total_steps": total_steps,
            "best_val_nll": round(best_nll, 4) if best_nll < 1e8 else None,
            "elapsed": round(time.time() - t0, 1), "log": log}, indent=1))

    snap_every = max(1, total_steps // args.snapshots)

    for epoch in range(args.epochs):
        batches = make_batches(train_rows, args.token_budget, args.prefix_cap,
                               args.seed, epoch, args.max_opts, args.max_opts_hi)
        if ddp:
            # DDP safety: every rank must run the SAME number of backward passes
            # or allreduce deadlocks — trim to a multiple of world.
            batches = batches[: (len(batches) // world) * world]
        for bi, batch_idx in enumerate(batches):
            if bi % world != rank:                    # naive shard by stride
                continue
            c = collate(train_rows, batch_idx, args.prefix_cap, pad_id,
                        args.max_opts, args.max_opts_hi, seed=epoch)
            if c is None:
                if ddp:
                    # keep allreduce in sync: dummy zero-grad pass
                    dummy = torch.zeros(1, 1, dtype=torch.long, device=device)
                    _ = branch_scores(ddp_model, dummy, dummy, amp=use_amp).sum() * 0.0
                    _.backward()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                continue
            input_ids, attn, groups, dists = c
            input_ids, attn = input_ids.to(device), attn.to(device)
            # cosine-with-warmup lr, per group
            scale = lr_at(step + 1)
            for gp, blr in zip(opt.param_groups, [lr_bb, args.head_lr]):
                gp["lr"] = blr * scale

            scores = branch_scores(ddp_model, input_ids, attn, amp=use_amp)
            loss, n_dec = group_loss(scores, groups, dists, device)
            if n_dec == 0:
                loss = scores.sum() * 0.0     # keep DDP allreduce in sync
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            tok_seen += int(attn.sum())

            if step % args.log_every == 0 and is_main:
                el = time.time() - t0
                log.append({"step": step, "loss": round(loss.item(), 4),
                            "tok_s": round(tok_seen / el), "elapsed": round(el, 1)})
                print(f"ep{epoch} step{step}/{total_steps} loss={loss.item():.4f} "
                      f"{tok_seen/el:.0f} tok/s", flush=True)
                dump()

            if step % args.val_every == 0:
                acc, nll = evaluate(raw, val_rows, device, pad_id, args.prefix_cap,
                                    budget=args.token_budget, amp=use_amp,
                                    max_opts=args.max_opts, max_opts_hi=args.max_opts_hi)
                if is_main:
                    log.append({"step": step, "val_acc": round(acc, 4), "val_nll": round(nll, 4)})
                    print(f"ep{epoch} step{step} VAL acc={acc:.4f} nll={nll:.4f}", flush=True)
                    if nll < best_nll:
                        best_nll = nll
                        raw.save(str(out / "best"))
                    dump()

            if is_main and step % snap_every == 0:
                raw.save(str(out / f"snapshot_{step}"))
                print(f"snapshot at step {step}", flush=True)

    acc, nll = evaluate(raw, val_rows, device, pad_id, args.prefix_cap,
                        budget=args.token_budget, max_rows=len(val_rows), amp=use_amp,
                        max_opts=args.max_opts, max_opts_hi=args.max_opts_hi)
    if is_main:
        log.append({"step": step, "final_val_acc": round(acc, 4), "final_val_nll": round(nll, 4)})
        raw.save(str(out / "final"))
        if nll < best_nll:
            raw.save(str(out / "best"))
            best_nll = nll
        (out / "metrics.json").write_text(json.dumps(
            {"final_val_acc": acc, "final_val_nll": nll, "best_val_nll": best_nll,
             "steps": step, "tok_seen": tok_seen, "hours": round((time.time() - t0) / 3600, 2)},
            indent=2))
        dump(status="done")
        print(f"DONE acc={acc:.4f} nll={nll:.4f} best_nll={best_nll:.4f}", flush=True)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
