#!/bin/bash
# 4B FSDP smoke test: 2 GPUs, 400 train rows, verifies forward/backward/save
# through FSDP2 + DeltaNet + grad-ckpt, and reload of saved weights.
set -u
cd $SLM_ROOT
PY=$SLM_ROOT/venv35/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=$SLM_ROOT/runs/smoke_v3
rm -rf $OUT

CUDA_VISIBLE_DEVICES=0,1 $PY -m torch.distributed.run \
  --nproc_per_node=2 --master_port=29581 \
  src/train_v3.py \
  --data_dir $SLM_ROOT/prepared_v2_full \
  --base $SLM_ROOT/models/Qwen3.5-4B-Base \
  --mode full --read_layer 21 --lr 5e-6 --head_lr 1e-3 \
  --epochs 1 --token_budget 4096 --max_opts 32 --max_opts_hi 64 --prefix_cap 2048 \
  --limit 400 --val_every 5 --log_every 1 --snapshots 2 --seed 31 \
  --out $OUT
echo "SMOKE_TRAIN_EXIT=$?"

# reload check: saved backbone must load into a fresh 4B DecisionModel
CUDA_VISIBLE_DEVICES="" $PY - <<'PYEOF'
import torch, json, sys
sys.path.insert(0, "$SLM_ROOT/src")
from model_v2 import DecisionModel
cfg = json.load(open("$SLM_ROOT/runs/smoke_v3/final/model_config.json"))
m = DecisionModel("$SLM_ROOT/models/Qwen3.5-4B-Base", read_layer=cfg["read_layer"], dtype=torch.float32)
sd = torch.load("$SLM_ROOT/runs/smoke_v3/final/backbone_ft.pt", map_location="cpu")
missing, unexpected = m.model.load_state_dict(sd, strict=False)
# only frozen params (embeddings/norms) may be missing
bad = [k for k in missing if any(t in k for t in ("proj", "gate", "up_", "down_"))]
print("RELOAD missing:", len(missing), "unexpected:", len(unexpected), "bad_missing:", len(bad))
head = torch.load("$SLM_ROOT/runs/smoke_v3/final/head.pt", map_location="cpu")
m.head.load_state_dict(head)
print("HEAD_RELOAD_OK", list(head.keys())[0], tuple(head[list(head.keys())[0]].shape))
assert not bad and not unexpected, "state dict mismatch"
print("SMOKE_RELOAD_OK")
PYEOF
echo "SMOKE_DONE rc=$?"
