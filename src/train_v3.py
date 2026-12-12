"""v3 trainer: FSDP2 (fully_shard) full fine-tuning for 4B-class decision models.

Why not DDP: 4B full-FT state (fp32 master + AdamW m/v + grads) ≈ 56GB > L40S 48GB.
FSDP2 shards params/grads/optimizer across ranks; per-GPU footprint ≈ 6-8GB + activations.

Same recipe as v2.x (Sieve-style): fp32 master weights, bf16 compute
(MixedPrecisionPolicy param_dtype=bf16, reduce_dtype=fp32), CE + 0.3xBrier,
token-budget batches, dynamic option cap k~U[max_opts, eff_hi], grad ckpt.

Model: model_v2.DecisionModel (layer truncation via read_layer, MLP head).
Layers are sharded individually (auto-wrap = per decoder layer); head stays
replicated fp32 (tiny). Frozen params (embeddings/norms) are sharded but
receive no grads — FSDP2 handles this.

Save: rank0 gathers full state dict (cpu_offload) and writes the same
backbone_ft.pt / head.pt / model_config.json layout as v2, so postprocess.py,
systemone_server.py and the DI chain work unchanged.

Usage:
  torchrun --nproc_per_node=7 src/train_v3.py --base ... --mode full ...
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

sys.path.insert(0, str(Path(__file__).parent))
from model_v2 import DecisionModel  # noqa: E402
from train_v2 import (  # noqa: E402
    BRIER_W, make_batches, collate, group_loss, evaluate, load_rows,
)

from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy  # noqa: E402
from torch.distributed.checkpoint.state_dict import (  # noqa: E402
    get_model_state_dict, StateDictOptions,
)


def branch_scores_fsdp(model, input_ids, attn):
    """Forward through FSDP-wrapped DecisionModel. Mixed precision is handled
    by the FSDP policy (param_dtype=bf16); head casts to fp32 internally."""
    out = model.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    last = attn.sum(1) - 1
    pooled = h[torch.arange(h.shape[0], device=h.device), last]
    return model.head(pooled.float())


def apply_fsdp(model: DecisionModel, device, reshard_after_forward: bool = True):
    """Shard each decoder layer, then the root backbone. Head stays replicated.

    The full fp32 model (~16GB for 4B) is staged on GPU once before sharding —
    fits in 48GB with room for the post-shard steady state (~6-8GB/GPU)."""
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16,
                              reduce_dtype=torch.float32,
                              output_dtype=None)
    model.model.to(device)
    for lyr in model.model.layers:
        fully_shard(lyr, mp_policy=mp, reshard_after_forward=reshard_after_forward)
    fully_shard(model.model, mp_policy=mp, reshard_after_forward=reshard_after_forward)
    model.head.to(device)                   # replicated fp32
    return model


def save_fsdp(model: DecisionModel, out_dir: str, rank: int):
    """Gather full state dict to rank0 CPU and save v2-compatible artifacts."""
    opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
    sd = get_model_state_dict(model, options=opts)
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        # keys from get_model_state_dict are DecisionModel-scoped ("model.layers.*",
        # "head.*"); v2 artifacts use backbone-only keys ("layers.*") so that
        # model.model.load_state_dict() in postprocess/server works unchanged.
        if model.lora is not None:
            bb = {k.removeprefix("model."): v for k, v in sd.items()
                  if k.startswith("model.") and "lora" in k}
            torch.save(bb, f"{out_dir}/lora.pt")
        else:
            bb = {k.removeprefix("model."): v for k, v in sd.items()
                  if k.startswith("model.")
                  and any(t in k for t in ("proj", "gate", "up_", "down_"))}
            torch.save(bb, f"{out_dir}/backbone_ft.pt")
        head_sd = {k.removeprefix("head."): v for k, v in sd.items() if k.startswith("head.")}
        if not head_sd:
            head_sd = model.head.state_dict()
        torch.save(head_sd, f"{out_dir}/head.pt")
        json.dump({"read_layer": model.read_layer, "hidden": model.hidden,
                   "lora": model.lora, "fsdp": True},
                  open(f"{out_dir}/model_config.json", "w"))
    dist.barrier()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="$SLM_ROOT/prepared_v2_full")
    ap.add_argument("--base", default="$SLM_ROOT/models/Qwen3.5-4B-Base")
    ap.add_argument("--out", default="$SLM_ROOT/runs/v3_pilot")
    ap.add_argument("--read_layer", type=int, default=21,
                    help="4B has 32 layers (8 full-attn @ interval 4); 21 = 2/3 depth "
                         "mirroring the 0.8B 16/24 recipe; 32 = full depth (PPLX-style)")
    ap.add_argument("--mode", default="full", choices=["full"])
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--token_budget", type=int, default=6144,
                    help="per-GPU token budget; 4B needs ~2-4x smaller than 0.8B's 6144")
    ap.add_argument("--prefix_cap", type=int, default=3072)
    ap.add_argument("--max_opts", type=int, default=32)
    ap.add_argument("--max_opts_hi", type=int, default=128)
    ap.add_argument("--decision_ceil", type=int, default=40000,
                    help="per-decision branch-token ceiling (bounds activation memory); "
                         "4B needs much smaller than 0.8B's 130k")
    ap.add_argument("--augment", default="")
    ap.add_argument("--augment_dev", default="")
    ap.add_argument("--warmup_frac", type=float, default=0.03)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val_every", type=int, default=200)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--snapshots", type=int, default=4)
    ap.add_argument("--no_grad_ckpt", action="store_true")
    ap.add_argument("--reshard_after_forward", type=int, default=1,
                    help="1 = reshard params after forward (saves mem, default); "
                         "0 = keep gathered (faster, needs mem)")
    ap.add_argument("--seed", type=int, default=31)
    args = ap.parse_args()

    # 4B activation memory: shrink the per-decision branch-token ceiling so a
    # single large-option decision can't blow up activations (0.8B used 130k).
    import train_v2
    train_v2.DECISION_TOKEN_CEIL = args.decision_ceil

    ddp = "RANK" in os.environ
    assert ddp, "train_v3 requires torchrun (FSDP needs a device mesh / process group)"
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    is_main = rank == 0
    torch.manual_seed(args.seed)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    if is_main:
        print(f"loading data from {args.data_dir}", flush=True)
    train_rows = load_rows(f"{args.data_dir}/train.parquet")
    val_rows = load_rows(f"{args.data_dir}/ckpt_dev.parquet")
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

    # ---- model: fp32 on CPU (RAM is plentiful: 754GB), then shard
    t0 = time.time()
    model = DecisionModel(args.base, read_layer=args.read_layer,
                          lora=None, dtype=torch.float32)
    model.train()                            # grad-ckpt requires train mode (v1 lesson)
    if not args.no_grad_ckpt:
        model.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    apply_fsdp(model, device, reshard_after_forward=bool(args.reshard_after_forward))
    # trainable_parameters() AFTER FSDP: params are now DTensors and the
    # optimizer must hold those references, not the pre-shard ones.
    params = model.trainable_parameters()
    n_train = sum(p.numel() for p in params)
    if is_main:
        print(f"model+FSDP ready in {time.time()-t0:.0f}s; trainable={n_train/1e9:.2f}B "
              f"read_layer={model.read_layer}/{model.num_layers}", flush=True)

    backbone_ps = [p for p in params if not any(p is hp for hp in model.head.parameters())]
    opt = torch.optim.AdamW([
        {"params": backbone_ps, "lr": args.lr},
        {"params": list(model.head.parameters()), "lr": args.head_lr},
    ], betas=(0.9, 0.95), weight_decay=0.01)

    # ---- schedule (identical shape to v2)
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
        batches = batches[: (len(batches) // world) * world]
        for bi, batch_idx in enumerate(batches):
            if bi % world != rank:
                continue
            c = collate(train_rows, batch_idx, args.prefix_cap, pad_id,
                        args.max_opts, args.max_opts_hi, seed=epoch)
            if c is None:
                # FSDP forward is a collective: every rank must run one
                dummy = torch.zeros(1, 1, dtype=torch.long, device=device)
                _ = branch_scores_fsdp(model, dummy, dummy).sum() * 0.0
                _.backward()
                opt.zero_grad(set_to_none=True)
                step += 1
                continue
            input_ids, attn, groups, dists = c
            input_ids, attn = input_ids.to(device), attn.to(device)
            scale = lr_at(step + 1)
            for gp, blr in zip(opt.param_groups, [args.lr, args.head_lr]):
                gp["lr"] = blr * scale

            scores = branch_scores_fsdp(model, input_ids, attn)
            loss, n_dec = group_loss(scores, groups, dists, device)
            if n_dec == 0:
                loss = scores.sum() * 0.0
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # FSDP2: torch.nn.utils.clip_grad_norm_ is DTensor-aware (FSDP1's
            # module.clip_grad_norm_ does not exist on fully_shard modules).
            torch.nn.utils.clip_grad_norm_(backbone_ps, 1.0)
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.0)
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
                # FSDP forward is a collective: EVERY rank must run evaluate()
                # (all-gather per layer), not just rank0 — otherwise rank0's
                # gathers block waiting for peers that never join (NCCL timeout).
                model.eval()
                acc, nll = evaluate(model, val_rows, device, pad_id, args.prefix_cap,
                                    budget=args.token_budget, amp=False,
                                    max_opts=args.max_opts, max_opts_hi=args.max_opts_hi)
                model.train()
                if is_main:
                    log.append({"step": step, "val_acc": round(acc, 4), "val_nll": round(nll, 4)})
                    print(f"ep{epoch} step{step} VAL acc={acc:.4f} nll={nll:.4f}", flush=True)
                    dump()
                # save is collective (get_model_state_dict all-gathers); all ranks
                # call it, rank0 writes. Gate the decision on a broadcast so every
                # rank agrees whether to save.
                improved = torch.tensor([1.0 if (is_main and nll < best_nll) else 0.0],
                                        device=device)
                dist.broadcast(improved, src=0)
                if improved.item() > 0:
                    if is_main:
                        best_nll = nll
                    save_fsdp(model, str(out / "best"), rank)
                dist.barrier()

            if step % snap_every == 0 and step > 0:
                save_fsdp(model, str(out / f"snapshot_{step}"), rank)
                if is_main:
                    print(f"snapshot at step {step}", flush=True)

    model.eval()
    acc, nll = evaluate(model, val_rows, device, pad_id, args.prefix_cap,
                        budget=args.token_budget, max_rows=len(val_rows), amp=False,
                        max_opts=args.max_opts, max_opts_hi=args.max_opts_hi)
    save_fsdp(model, str(out / "final"), rank)
    if is_main:
        log.append({"step": step, "final_val_acc": round(acc, 4), "final_val_nll": round(nll, 4)})
        if nll < best_nll:
            best_nll = nll
        (out / "metrics.json").write_text(json.dumps(
            {"final_val_acc": acc, "final_val_nll": nll, "best_val_nll": best_nll,
             "steps": step, "tok_seen": tok_seen, "hours": round((time.time() - t0) / 3600, 2)},
            indent=2))
        dump(status="done")
        print(f"DONE acc={acc:.4f} nll={nll:.4f} best_nll={best_nll:.4f}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
